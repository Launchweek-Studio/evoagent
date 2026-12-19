"""docker_sandbox.py: bounded output and a copy_out that does not trust the archive."""
from __future__ import annotations

import asyncio
import os

import pytest

from evoagent.sandbox.docker_sandbox import DockerSandbox
from evoagent.snapshots import Snapshots

from conftest import IMAGE


def in_box(docker_client, body, **kw):
    async def go():
        async with DockerSandbox(IMAGE, client=docker_client, labels={"evoagent.test": "sandbox"}, **kw) as box:
            return await body(box)
    return asyncio.run(go())


def test_copy_out_handles_links_and_drops_git_and_special_files(docker_client, tmp_path):
    setup = ("cd /work && mkdir -p pkg sub/.git && echo hi > a.py && ln a.py hard.py && "
             "ln -s a.py rel_link && ln -s /etc/passwd abs_link && ln -s ../../etc esc_link && "
             "echo cfg > sub/.git/config && echo x > sub/kept.txt && mkfifo pipe && "
             "printf '#!/bin/sh\\n' > run.sh && chmod 4755 run.sh")

    async def body(box):
        res = await box.exec(setup, 30)
        assert res.exit_code == 0, res.output
        await box.copy_out("/work", tmp_path / "out")
    in_box(docker_client, body)
    out = tmp_path / "out"
    assert (out / "hard.py").read_text() == "hi\n" and not os.path.islink(out / "hard.py")
    assert os.readlink(out / "rel_link") == "a.py"
    assert not os.path.lexists(out / "abs_link") and not os.path.lexists(out / "esc_link")
    assert not (out / "sub" / ".git").exists() and (out / "sub" / "kept.txt").exists()
    assert not os.path.lexists(out / "pipe")
    assert (out / "run.sh").stat().st_mode & 0o7777 == 0o755  # setuid dropped


def test_exec_and_read_file_output_is_bounded(docker_client):
    async def body(box):
        zero = await box.exec("head -c 50000000 /dev/zero | tr '\\0' a", 30)
        await box.exec("seq 1 200000 > /work/big.txt", 30)
        return zero, await box.read_file("/work/big.txt", 1000), await box.read_file("/dev/zero", 1000)
    zero, big, dev = in_box(docker_client, body)
    assert zero.exit_code == 0 and len(zero.output) < 600_000 and "bytes omitted" in zero.output
    assert big.output.startswith("1\n2\n") and big.output.endswith("199999\n200000\n") and len(big.output) < 1100
    assert dev.exit_code == 1 and "not a regular file" in dev.output


def test_a_failed_start_leaves_no_container(docker_client):
    with pytest.raises(Exception):
        in_box(docker_client, lambda box: None, network="no-such-network-evo")
    assert not docker_client.containers.list(all=True, filters={"label": "evoagent.test=sandbox"})


def test_copy_out_refuses_chained_escapes_and_hard_links_to_symlinks(docker_client, tmp_path):
    chain = "a/" * 20 + "../" * 20
    setup = (f"cd /work && ln -s . a && ln -s {chain} root && echo x > f && ln -s f lf && "
             "ln -P lf hard_to_link && dd if=/dev/zero of=big bs=1k count=64 2>/dev/null && ln big big2")

    async def body(box):
        res = await box.exec(setup, 30)
        assert res.exit_code == 0, res.output
        refused = await box.copy_out("/work", tmp_path / "out")
        with pytest.raises(RuntimeError, match="larger than"):
            await box.copy_out("/work", tmp_path / "small", max_bytes=100_000)  # hard-link copies count
        return refused
    refused = in_box(docker_client, body)
    out = tmp_path / "out"
    assert "root" in refused and not os.path.lexists(out / "root")
    assert os.readlink(out / "hard_to_link") == "f" and os.readlink(out / "a") == "."


def test_read_file_through_a_symlink_and_copy_out_of_a_stopped_container(docker_client, tmp_path):
    async def body(box):
        await box.exec("seq 1 100000 > /work/big.txt && ln -s big.txt /work/link.txt", 30)
        via_link = await box.read_file("/work/link.txt", 1000)
        await box.exec("echo kept > /work/result.txt", 30)
        await asyncio.to_thread(box.container.stop, timeout=1)  # e.g. the daemon stopped it
        await box.copy_out("/work", tmp_path / "out")
        return via_link
    via_link = in_box(docker_client, body)
    assert "bytes omitted" in via_link.output and via_link.output.endswith("100000\n")
    assert (tmp_path / "out" / "result.txt").read_text() == "kept\n"


def test_a_base_symlink_pointing_outside_survives_the_round_trip(docker_client, tmp_path):
    base_dir = tmp_path / "base"
    (base_dir / "pkg").mkdir(parents=True)
    (base_dir / "pkg" / "m.py").write_text("v = 1\n")
    (base_dir / "tz").symlink_to("/usr/share/zoneinfo/UTC")
    snap = Snapshots(tmp_path / "snap.git")
    base = snap.commit(base_dir, [], "base")

    async def body(box):
        await box.copy_in(snap.checkout(base, tmp_path / "in"), "/work")
        await box.exec("echo 'v = 2' > /work/pkg/m.py && ln -sf /etc/passwd /work/new_abs", 30)
        return await box.copy_out("/work", tmp_path / "out")
    refused = in_box(docker_client, body)
    child = snap.commit(tmp_path / "out", [base], "child", keep=refused)
    assert sorted(refused) == ["new_abs", "tz"]
    assert snap.changed_paths(base, child) == ["pkg/m.py"]   # tz kept, new_abs never stored


def test_a_docker_conflict_while_removing_a_sandbox_is_retried(monkeypatch):
    from types import SimpleNamespace
    from docker.errors import APIError
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda s: real_sleep(0))

    def sandbox(*statuses):
        left = list(statuses)

        def remove(force):
            if left:
                raise APIError("no", response=SimpleNamespace(status_code=left.pop(0)))
        box = DockerSandbox(IMAGE, client=object())
        box.container = SimpleNamespace(remove=remove)
        return box, left
    box, left = sandbox(409, 409)
    asyncio.run(box.destroy())
    assert left == [] and box.container is None
    for statuses in ((500,), (409,) * 6):                   # a real error, or a conflict that never clears
        with pytest.raises(APIError):
            asyncio.run(sandbox(*statuses)[0].destroy())
