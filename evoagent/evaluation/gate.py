# evoagent/evaluation/gate.py
"""Evaluation gate: AIRA2 Hidden Consistent Evaluation adapted to test suites.

EvaluationGate is SPEC.md's 7-step gate, hardened against code that runs in one step and
acts in a later one. EvalResult is the shared one from models.py and carries per-test rows
for regression and search (never holdout). The collected test ids must match the manifest,
not only their count, for every suite. Each suite starts in a restarted container (no
leftover process, however many pids it holds) with a fresh, empty report directory, and
sees only its own hidden tests. Protected paths are restored again after install_cmd, and
only manifest names go back to agents. Known limit: candidate code runs inside the pytest
process of each suite, so it can still forge that suite's report; the critic is the backstop.
DockerGateSandboxes and GateBox give the gate its sandbox.
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import os
import secrets
import shutil
import tarfile
import tempfile
from collections.abc import Iterable
from pathlib import Path

from ..models import EvalResult
from ..sandbox.docker_sandbox import DockerSandbox
from .gate_checks import SuiteResult, count_ok, matches, parse_junit, protected_hits


NO_REPORT = "<no junit report>"
DID_NOT_RUN = "<suite did not run>"
OUTSIDE_MANIFEST = "<report has entries outside the manifest, e.g. collection errors>"


class EvaluationGate:
    def __init__(self, task, manifest, sandboxes, sealed, timeout_s: int = 900):
        self.task, self.manifest = task, manifest
        self.sandboxes, self.sealed, self.timeout_s = sandboxes, sealed, timeout_s

    async def evaluate(self, cand) -> EvalResult:
        flags = []
        if touched := protected_hits(cand.changed_paths, self.task.protected_globs):
            flags.append(f"protected paths edited, reverted before grading: {touched}")
        m, hidden = self.manifest, Path(self.task.hidden_dir)

        async with self.sandboxes.fresh() as box:          # same image as the dev sandbox
            await box.copy_in(cand.workspace, "/work")
            await box.restore_from_base(self.task.protected_globs)  # base version, or delete if new
            install = await box.run(self.task.install_cmd, self.timeout_s)  # registry-only network
            if self.task.install_cmd and install.exit_code != 0:
                return EvalResult("rejected", reason=f"install_cmd failed (exit {install.exit_code})", flags=flags)
            await box.restore_from_base(self.task.protected_globs)  # again: install ran workspace code
            await box.disconnect_network()                  # nothing runs online past here
            # Hidden tests arrive one suite at a time, so code running in a suite never sees the
            # tests of a later one; the runner config comes first.
            with tempfile.TemporaryDirectory() as cfg:
                shutil.copy2(hidden / "pytest.ini", cfg)
                await box.copy_in(cfg, "/eval")

            reg = await self._suite(box, "regression")
            rows = [("regression", t, o) for t, o in reg.outcomes if t in set(m.ids["regression"])]
            if reg.failed_ids or not count_ok(reg, m.counts["regression"], m.ids["regression"]):
                return EvalResult("rejected", reason="regression", flags=flags, test_results=rows,
                                  visible_failures=visible_failures(reg, m.ids["regression"]))

            await box.copy_in(hidden / "search", "/eval/search")
            search = await self._suite(box, "search")
            if not count_ok(search, m.counts["search"], m.ids["search"]):
                return EvalResult("rejected", flags=flags, test_results=rows, reason=(
                    f"collected {search.collected} of {m.counts['search']} hidden tests"
                    if search.collected != m.counts["search"] else "hidden test report does not match the manifest"))

            await box.copy_in(hidden / "holdout", "/eval/holdout")
            hold = await self._suite(box, "holdout")
            if not count_ok(hold, m.counts["holdout"], m.ids["holdout"]):
                hold = SuiteResult(0, 0, ["<holdout report does not match the manifest>"])

        self.sealed.write(cand.id, hold)                     # never returned to anyone
        return EvalResult("scored", search.pass_rate, flags=flags,
                          test_results=rows + [("search", t, o) for t, o in search.outcomes])

    async def _suite(self, box, name: str) -> SuiteResult:
        return await run_suite(box, getattr(self.task.runner, name), name, self.timeout_s)


def visible_failures(res: SuiteResult, expected: Iterable[str]) -> list[str]:
    """Regression failures safe to show the next agent: names from the manifest and fixed
    markers only. Anything else in the report was written by the run, i.e. possibly by the
    candidate, and could carry hidden test text."""
    known = set(expected)
    named = [t for t in res.failed_ids if t in known or t in (NO_REPORT, DID_NOT_RUN)]
    if len(named) < len(res.failed_ids):
        named.append(OUTSIDE_MANIFEST)
    collected = {t for t, _ in res.outcomes}
    return list(dict.fromkeys(named)) + [f"{t} (not collected)" for t in sorted(known - collected)]


async def run_suite(box, cmd: str, name: str, timeout_s: float) -> SuiteResult:
    """Run one suite with its evaluator-owned command and config, e.g.
    pytest -c /eval/pytest.ini --rootdir /eval --junitxml /eval/out/search.xml /eval/search"""
    await box.reset()                                       # no leftover process, an empty /eval/out
    res = await box.run(cmd, timeout_s)                     # exit code otherwise ignored
    if res.exit_code in (125, 126, 127):                    # timeout(1) or bash could not start it
        return SuiteResult(0, 0, [DID_NOT_RUN])
    try:
        return parse_junit(await box.read(f"/eval/out/{name}.xml"))
    except (FileNotFoundError, ValueError, SyntaxError, LookupError):
        return SuiteResult(collected=0, passed=0, failed_ids=[NO_REPORT])


def tree_entries(root: Path) -> dict[str, bool]:
    """Every path under root, without following links -> is it a real directory."""
    out: dict[str, bool] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root)
        for name in dirnames + filenames:
            p = Path(dirpath, name)
            out[(rel_dir / name).as_posix()] = p.is_dir() and not p.is_symlink()
    return out


def restore_plan(work_entries: dict[str, bool], base: Path, globs: Iterable[str]) -> tuple[list[str], list[str]]:
    """(paths to delete from the workspace, base files to copy over it) so every protected
    path is exactly the base version: new protected files are deleted, and whatever sits
    where a base file or one of its parent directories must go (an edited file, a symlink,
    a file in place of a directory) is removed first."""
    globs = tuple(globs)
    restore = sorted(p for p, is_dir in tree_entries(base).items() if not is_dir and matches(p, globs))
    remove = {p for p in work_entries if matches(p, globs) and p not in restore}
    for rel in restore:
        parts = rel.split("/")
        for i in range(1, len(parts)):
            parent = "/".join(parts[:i])
            if parent in work_entries and not work_entries[parent]:
                remove.add(parent)
        if rel in work_entries:
            remove.add(rel)
    # Deleting a directory deletes what is under it.
    pruned = sorted(p for p in remove if not any(p.startswith(q + "/") for q in remove))
    return pruned, restore


class GateBox:
    """The eval sandbox as the gate sees it: copy_in, restore_from_base, run,
    disconnect_network, read. `trace` records each run with the networks attached."""

    def __init__(self, box: DockerSandbox, base_dir: Path, max_output: int = 8000):
        self.box, self.base_dir, self.max_output = box, Path(base_dir), max_output
        self.trace: list[tuple] = []

    async def copy_in(self, src: str | Path, dest: str) -> None:
        # /work belongs to the agent user; everything else the candidate's code can read, not change.
        await self.box.copy_in(src, dest, uid=None if dest == "/work" else 0)

    async def work_entries(self) -> dict[str, bool]:
        """/work as it is in the container now (install_cmd may have changed it): path ->
        is it a real directory. Fails closed if the listing is incomplete."""
        res = await self.box.exec("cd /work && chmod -R u+rwX . 2>/dev/null; "
                                  "find . -mindepth 1 -printf '%y %P\\0' && printf END", 300, keep=64 << 20)
        if res.exit_code != 0 or not res.output.endswith("END"):
            raise RuntimeError(f"could not list /work: {res.output[-300:]}")
        return {path: kind == "d" for kind, _, path in
                (item.partition(" ") for item in res.output[:-3].split("\0") if item)}

    async def reset(self) -> None:
        """Restart the container, so no candidate process survives (a pid-hoarding daemon
        included), and give the next suite a fresh, empty /eval/out: root moves the old one
        aside, since the candidate owns it and may have made it read-only."""
        await asyncio.to_thread(self.box.container.restart, timeout=1)
        if await self.box.networks():
            await self.box.disconnect_network()
        moved = await self.box.exec(
            f"if [ -e /eval/out ]; then mv /eval/out /eval/.out-{secrets.token_hex(4)}; fi", 30, user="root")
        if moved.exit_code != 0:
            raise RuntimeError(f"could not clear /eval/out: {moved.output[-300:]}")
        with tempfile.TemporaryDirectory() as empty:  # the only place tests may write
            await self.box.copy_in(empty, "/eval/out")
        self.trace.append(("reset", await self.box.networks()))

    async def restore_from_base(self, globs: Iterable[str]) -> None:
        remove, restore = restore_plan(await self.work_entries(), self.base_dir, globs)
        if remove:
            listing = f"/tmp/.evo-remove-{secrets.token_hex(4)}"
            await self._put(Path(listing).parent, {Path(listing).name: "\0".join(remove).encode()})
            res = await self.box.exec(f"cd /work && xargs -0 -r rm -rf -- < {listing}; rm -f {listing}", 120)
            if res.exit_code != 0:
                raise RuntimeError(f"restoring protected paths failed: {res.output[-500:]}")
        if restore:
            await self._put(Path("/work"), {rel: (self.base_dir / rel) for rel in restore})
        self.trace.append(("restore", remove, restore))

    async def _put(self, dest: Path, files: dict[str, bytes | Path]) -> None:
        """Write files (bytes, or a host file to copy, symlinks kept) under dest, owned by
        the agent user, with real parent directories."""
        bio, dirs = io.BytesIO(), set()
        with tarfile.open(fileobj=bio, mode="w") as tar:
            for rel, data in files.items():
                parts = rel.split("/")
                for i in range(1, len(parts)):
                    d = "/".join(parts[:i])
                    if d not in dirs:
                        dirs.add(d)
                        ti = tarfile.TarInfo(d)
                        ti.type, ti.mode, ti.uid, ti.gid = tarfile.DIRTYPE, 0o755, self.box.uid, self.box.uid
                        tar.addfile(ti)
                if isinstance(data, Path):
                    ti = tar.gettarinfo(str(data), arcname=rel)
                    ti.uid = ti.gid = self.box.uid
                    ti.uname = ti.gname = ""
                    with open(data, "rb") if ti.isreg() else contextlib.nullcontext() as f:
                        tar.addfile(ti, f)
                else:
                    ti = tarfile.TarInfo(rel)
                    ti.size, ti.mode, ti.uid, ti.gid = len(data), 0o600, self.box.uid, self.box.uid
                    tar.addfile(ti, io.BytesIO(data))
        if not await asyncio.to_thread(self.box.container.put_archive, str(dest), bio.getvalue()):
            raise RuntimeError(f"copy into {dest} failed")

    async def run(self, cmd: str, timeout: float):
        self.trace.append(("run", cmd, await self.box.networks()))
        return await self.box.exec(cmd, timeout, max_output=self.max_output)

    async def disconnect_network(self) -> None:
        await self.box.disconnect_network()
        self.trace.append(("disconnect", await self.box.networks()))

    async def read(self, path: str) -> bytes:
        return await self.box.read_bytes(path)


class DockerGateSandboxes:
    """`fresh()` gives a new eval sandbox from the dev image, on the registry-only network
    until the gate cuts it. `last_trace` keeps the most recent box's trace."""

    def __init__(self, image: str, base_dir: str | Path, *, network: str = "registry",
                 cpus: float = 2.0, memory: str = "4g", pids_limit: int = 512, client=None,
                 labels: dict[str, str] | None = None):
        self.image, self.base_dir, self.network = image, Path(base_dir), network
        self.cpus, self.memory, self.pids_limit, self.client = cpus, memory, pids_limit, client
        self.labels = labels or {}
        self.last_trace: list[tuple] = []

    @contextlib.asynccontextmanager
    async def fresh(self):
        box = DockerSandbox(self.image, cpus=self.cpus, memory=self.memory, pids_limit=self.pids_limit,
                            network=self.network, client=self.client,
                            labels={"evoagent.role": "gate", **self.labels})
        async with box:
            gate_box = GateBox(box, self.base_dir)
            try:
                yield gate_box
            finally:
                self.last_trace = gate_box.trace
