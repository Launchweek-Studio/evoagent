"""A full worker trajectory on tasks/example: real Docker sandbox, scripted fake LLM."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from evoagent.agent.prompts import RUNG_MESSAGES
from evoagent.agent.react import Worker
from evoagent.config import Config, load_task
from evoagent.models import Job, Mode
from evoagent.snapshots import Snapshots
from fixes import FULL_FIX
from helpers import NOTES, ScriptedLLM, call, texts, tool_results

TASK = Path(__file__).resolve().parent.parent / "tasks" / "example" / "task.yaml"

FIXED_CORE = FULL_FIX


@pytest.fixture
def make_worker(tmp_path, docker_client):
    def make(llm, run="run"):
        cfg = Config(max_steps=12, command_timeout_s=60, job_timeout_s=600)
        return Worker(config=cfg, task=load_task(TASK), snapshots=Snapshots(tmp_path / "snap.git"),
                      llm=llm, run_dir=tmp_path / run)
    return make


def leftover_containers(client, cand_id):
    return client.containers.list(all=True, filters={"label": f"evoagent.candidate={cand_id}"})


def test_scripted_worker_fixes_the_example_task(make_worker, docker_client, tmp_path):
    llm = ScriptedLLM([
        [call("t1", "run_visible_tests")],
        [call("t2", "read_file", {"path": "textstats/core.py"})],
        [call("t3", "write_file", {"path": "textstats/core.py", "content": FIXED_CORE})],
        [call("t4", "run_visible_tests"),
         call("t5", "bash", {"command": "python -m pytest -q -p no:cacheprovider tests && cd /tmp"})],
        [call("t6", "bash", {"command": "pwd"})],
        [call("t7", "submit", {"notes": NOTES})],
    ])
    worker = make_worker(llm)
    cand = asyncio.run(worker(Job(1, Mode.DRAFT), 0))

    seen = tool_results(llm.requests[-1])
    assert "4 failed, 2 passed" in seen["t1"]["content"]           # the bugs are real
    assert "return text.lower().split()" in seen["t2"]["content"]
    assert seen["t3"]["content"].startswith("Wrote ")
    assert "6 passed" in seen["t4"]["content"] and "failed" not in seen["t4"]["content"]
    assert "3 passed" in seen["t5"]["content"]                     # regression suite still passes
    assert seen["t6"]["content"].startswith("/tmp\n")              # the shell kept its cwd
    assert "exit code: 0" in seen["t6"]["content"]

    snap = worker.snapshots
    assert cand.changed_paths == ["textstats/core.py"]
    out = snap.checkout(cand.commit_sha, tmp_path / "check")
    assert (out / "textstats" / "core.py").read_text() == FIXED_CORE
    assert not (out / ".git").exists() and not (out / "visible_tests").exists()
    assert (Path(cand.workspace) / "textstats" / "core.py").read_text() == FIXED_CORE
    assert snap.merge_base(cand.commit_sha, worker.base_sha) == worker.base_sha
    assert json.loads(cand.notes) == NOTES
    assert (cand.tokens_in, cand.tokens_out) == (60, 12)

    rows = [json.loads(line) for line in Path(cand.trajectory_path).read_text().splitlines()]
    assert rows[0]["kind"] == "context" and "textstats.words() must split" in rows[0]["text"]
    observed = {r["tool"]: r for r in rows if r["kind"] == "observe" and r["tool"] == "write_file"}
    assert observed["write_file"]["edited"] == ["textstats/core.py"]
    assert rows[-1] == {**rows[-1], "kind": "end", "stop": "submit", "submitted": True}
    assert not leftover_containers(docker_client, cand.id)


def test_repeated_real_errors_trigger_diagnose(make_worker):
    turns = [[call(f"e{i}", "bash", {"command": "python -c 'import nosuchmod'"})] for i in range(3)]
    llm = ScriptedLLM(turns + [[call("s", "submit", {"notes": NOTES})]])
    cand = asyncio.run(make_worker(llm)(Job(2, Mode.DRAFT), 0))
    assert "ModuleNotFoundError" in tool_results(llm.requests[-1])["e2"]["content"]
    assert texts(llm.requests[3][-1]) == [RUNG_MESSAGES["DIAGNOSE"]]
    rows = [json.loads(line) for line in Path(cand.trajectory_path).read_text().splitlines()]
    assert [r["rung"] for r in rows if r["kind"] == "rung"] == ["DIAGNOSE"]
    assert cand.changed_paths == []


def test_a_crashed_container_fails_only_its_own_job(make_worker, docker_client):
    async def kill_own_container(n):
        if n == 2:  # after the first tool call has run
            for c in docker_client.containers.list(filters={"label": "evoagent.job=10"}):
                c.kill()

    crashing = ScriptedLLM([[call("a", "bash", {"command": "echo hi"})],
                            [call("b", "bash", {"command": "echo again"})],
                            [call("c", "submit", {"notes": NOTES})]], on_call=kill_own_container)
    healthy = ScriptedLLM([[call("x", "bash", {"command": "sleep 2; echo fine"})],
                           [call("y", "submit", {"notes": NOTES})]])

    async def both():
        return await asyncio.gather(make_worker(crashing, "run_a")(Job(10, Mode.DRAFT), 0),
                                    make_worker(healthy, "run_b")(Job(11, Mode.DRAFT), 1),
                                    return_exceptions=True)
    crashed, ok = asyncio.run(both())
    assert isinstance(crashed, Exception)
    assert ok.commit_sha and json.loads(ok.notes) == NOTES
    assert not docker_client.containers.list(all=True, filters={"label": "evoagent.job=10"})
    assert not leftover_containers(docker_client, ok.id)
