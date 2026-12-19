"""One-time split of behaviour tests into visible / search / holdout, the manifest, and
flaky-test quarantine on the base commit (SPEC.md Mechanism 2, Rule 1)."""
from __future__ import annotations

import hashlib
import json
import shlex
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from ..config import SplitConfig, TaskSpec
from .gate import DID_NOT_RUN, NO_REPORT, run_suite

RUNNER_INI = """\
# Evaluator-owned runner config: regression and hidden suites are collected with this file,
# never with the workspace's pytest.ini, pyproject.toml, setup.cfg or tox.ini.
[pytest]
junit_family = xunit1
addopts =
    -p no:cacheprovider
"""


def split_tests(test_files: list[str], seed: str, ratios=(0.6, 0.2, 0.2)) -> dict[str, list[str]]:
    """One-time, deterministic split of behaviour-test files into
    visible / search / holdout. Same seed -> same split forever."""
    ranked = sorted(test_files, key=lambda f: hashlib.sha256(f"{seed}:{f}".encode()).hexdigest())
    n = len(ranked)
    a = round(n * ratios[0])
    b = a + round(n * ratios[1])
    return {"visible": ranked[:a], "search": ranked[a:b], "holdout": ranked[b:]}


def choose_ratios(n_files: int, split: SplitConfig) -> tuple[float, float, float]:
    """60/20/20 below `large_from_files` test files, 80/10/10 from there on."""
    return tuple(split.small if n_files < split.large_from_files else split.large)


@dataclass
class Manifest:
    seed: str
    ratios: list[float]
    files: dict[str, list[str]]   # behaviour-test files per split
    counts: dict[str, int]        # collected tests per graded suite on the base commit
    ids: dict[str, list[str]]     # their node ids: the gate requires exactly these
    quarantined: list[str]        # regression tests deselected: flaky or skipped on the base

    def dump(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> Manifest:
        return cls(**json.loads(Path(path).read_text()))


def write_runner_config(hidden_dir: Path, quarantined: list[str]) -> None:
    lines = "".join(f"    {shlex.quote('--deselect=' + t)}\n" for t in quarantined)  # addopts is shlex-split
    (hidden_dir / "pytest.ini").write_text(RUNNER_INI + lines)


def write_split(task: TaskSpec, parts: dict[str, list[str]]) -> None:
    """Copy the behaviour tests into place: visible ones for the dev sandbox, search and
    holdout ones into the hidden store."""
    dests = {"visible": task.visible_tests_dir, "search": task.hidden_dir / "search",
             "holdout": task.hidden_dir / "holdout"}
    for suite, dest in dests.items():
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        for name in parts[suite]:
            shutil.copy2(task.behaviour_tests_dir / name, dest / name)


async def prepare_task(task: TaskSpec, sandboxes, *, split: SplitConfig = SplitConfig(),
                       runs: int = 3, timeout_s: float = 900) -> Manifest:
    """Split the task's behaviour tests, then run the suites on the base commit (the
    sandboxes' base_dir) in the gate's own environment: the regression suite `runs` times to
    quarantine flaky tests, then each graded suite once to record what the gate must collect.
    Writes the visible and hidden directories, the runner config and the manifest."""
    if not (task.behaviour_tests_dir and task.hidden_dir and task.manifest and task.split_seed
            and task.runner.search and task.runner.holdout):
        raise ValueError("task.yaml needs behaviour_tests_dir, hidden_dir, manifest, split_seed "
                         "and runner.search / runner.holdout")
    task.manifest.unlink(missing_ok=True)  # a failed run must not leave an old manifest over a new split
    files = sorted(p.name for p in task.behaviour_tests_dir.glob("test_*.py"))
    ratios = choose_ratios(len(files), split)
    parts = split_tests(files, task.split_seed, ratios)
    if not parts["search"] or not parts["holdout"]:
        raise ValueError(f"{len(files)} behaviour test files are too few for a hidden split")
    write_split(task, parts)
    write_runner_config(task.hidden_dir, [])

    async with sandboxes.fresh() as box:
        await box.copy_in(sandboxes.base_dir, "/work")
        await box.run(task.install_cmd, timeout_s)
        await box.disconnect_network()
        await box.copy_in(task.hidden_dir, "/eval")
        base_runs = [await run_suite(box, task.runner.regression, "regression", timeout_s) for _ in range(runs)]
        _require_collected({"regression": r for r in base_runs})
        seen = [dict(r.outcomes) for r in base_runs]
        all_ids = sorted(set().union(*seen))
        flaky = [t for t in all_ids if len({s.get(t) for s in seen}) > 1]
        skipped = [t for t in all_ids if t not in flaky and seen[0][t] == "skip"]
        quarantined = sorted(flaky + skipped)
        write_runner_config(task.hidden_dir, quarantined)
        await box.copy_in(task.hidden_dir, "/eval")
        suites = {name: await run_suite(box, getattr(task.runner, name), name, timeout_s)
                  for name in ("regression", "search", "holdout")}

    _require_collected(suites)
    ids = {name: sorted(t for t, _ in r.outcomes) for name, r in suites.items()}
    if set(ids["regression"]) != set(all_ids) - set(quarantined):  # --deselect matches by prefix
        raise RuntimeError("deselecting the quarantined tests also dropped: "
                           f"{sorted(set(all_ids) - set(quarantined) - set(ids['regression']))}")
    if failing := sorted(t for t, o in suites["regression"].outcomes if o != "pass"):
        raise RuntimeError(f"regression tests that fail on the base commit every time: {failing}")
    for suite in ("search", "holdout"):
        if empty := [f for f in parts[suite] if not any(t.startswith(f"{suite}/{f}::") for t in ids[suite])]:
            raise RuntimeError(f"{suite} files with no collected test on the base commit: {empty}")
    manifest = Manifest(seed=task.split_seed, ratios=list(ratios), files=parts,
                        counts={name: r.collected for name, r in suites.items()}, ids=ids,
                        quarantined=quarantined)
    manifest.dump(task.manifest)
    return manifest


def _require_collected(results: dict) -> None:
    broken = [f for r in results.values() for f in r.failed_ids
              if f.endswith("(collection failure)") or f in (NO_REPORT, DID_NOT_RUN)]
    if broken:
        raise RuntimeError(f"tests that do not collect on the base commit: {broken}")
