"""cli.py without Docker: status and select on a fixture run directory."""
from __future__ import annotations

import json

from typer.testing import CliRunner

from evoagent.cli import app
from evoagent.config import Config
from evoagent.db import ProgramDB
from evoagent.evaluation.gate_checks import SuiteResult
from evoagent.models import Candidate, EvalResult, Job, Mode
from evoagent.sealed import SealedStore

runner = CliRunner()


def fixture_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"task": "t", "task_name": "example", "started_at": 0,
                                              "config": Config(workers=4).model_dump(mode="json")}))
    db, sealed = ProgramDB(run / "programs.db"), SealedStore(run / "sealed.db")
    results = [("a", EvalResult("scored", 0.5)), ("b", EvalResult("scored", 1.0, critic_verdict="clean")),
               ("c", EvalResult("rejected", reason="regression")),
               ("d", EvalResult("rejected", reason="collected 1 of 2 hidden tests")),
               ("e", EvalResult("quarantined", reason="critic violation (claimed search score 1.0000)",
                                critic_verdict="violation"))]
    for i, (pid, res) in enumerate(results, start=1):
        job = Job(i, Mode.DRAFT)
        db.job_started(job, i % 4)
        db.record(job, Candidate(id=pid, workspace="", commit_sha=f"{i:040x}", trajectory_path="",
                                 tokens_in=100, tokens_out=10), res)
        sealed.write(pid, SuiteResult(2, 2 if pid == "b" else 1))
    crashed = Job(6, Mode.REFINE)
    db.job_started(crashed, 0)
    db.job_failed(crashed, "RuntimeError('boom')")
    for i in range(7, 11):                           # four jobs in flight at once
        db.job_started(Job(i, Mode.REFINE), i - 7)
    (run / "audits.jsonl").write_text(json.dumps({"program_id": "b", "verdict": "clean",
                                                  "tokens_in": 900, "tokens_out": 50}) + "\n")
    (run / "trajectories").mkdir()
    for name in ("a", "b", "c", "d", "e", "crashed"):     # the crashed job spent tokens too
        (run / "trajectories" / f"{name}.jsonl").write_text(
            json.dumps({"kind": "reason", "step": 1, "tokens_in": 100, "tokens_out": 10}) + "\n"
            + json.dumps({"kind": "act", "step": 1, "tool": "bash"}) + "\n")
    return run


def test_status_shows_running_jobs_population_plateau_rejections_and_tokens(tmp_path):
    out = runner.invoke(app, ["status", str(fixture_run(tmp_path))])
    assert out.exit_code == 0, out.output
    text = out.output
    assert "Jobs: 4 running, 5 done, 1 failed" in text
    assert text.index(" b ") < text.index(" a ") and "clean" in text          # best first, with verdicts
    assert "Plateau: no (4 evaluations without a gain of 0.01, window 12)" in text
    assert "Rejections:" in text and all(k in text for k in (
        "regression 1", "short count 1", "critic violation 1", "crashed job 1"))
    assert "Tokens: workers 600 in / 60 out; critic 900 in / 50 out over 1 audits" in text
    assert "holdout" not in text.lower()                                        # status never opens sealed.db


def test_select_writes_the_report_and_exits_nonzero_without_a_winner(tmp_path):
    run = fixture_run(tmp_path)
    out = runner.invoke(app, ["select", str(run)])
    assert out.exit_code == 0 and "Winner: `b`" in out.output and "holdout score 1.0000" in out.output
    assert (run / "report.md").read_text() == out.output.rstrip("\n") + "\n"
    assert runner.invoke(app, ["select", str(run), "--finalists", "0"]).exit_code == 2  # usage error
    db = ProgramDB(run / "programs.db")                    # leave only a finalist needing sign-off
    db.conn.execute("UPDATE programs SET critic_verdict = 'suspicious'")
    db.conn.commit()
    held = runner.invoke(app, ["select", str(run)])
    assert held.exit_code == 1 and "No finalist can be picked." in held.output
    assert runner.invoke(app, ["select", str(run), "--approve", "b"]).exit_code == 0


def test_run_needs_init_task_first_and_status_needs_a_run_dir(tmp_path):
    task = tmp_path / "task"
    (task / "repo").mkdir(parents=True)
    (task / "task.yaml").write_text(
        "name: t\nrepo: repo\ngoal: g\nvisible_tests_dir: v\nmanifest: split/manifest.json\n"
        "runner: {visible: x, regression: y}\nprotected_globs: []\n")
    out = runner.invoke(app, ["run", str(task)])
    assert out.exit_code == 2 and "init-task" in out.output
    (task / "task.yaml").write_text((task / "task.yaml").read_text().replace("split/", "repo/split/"))
    bad = runner.invoke(app, ["run", str(task)])           # a bad task file is a clean error
    assert bad.exit_code == 2 and "inside repo" in bad.output
    assert runner.invoke(app, ["status", str(tmp_path)]).exit_code != 0


def test_failure_backoff_slows_new_jobs_after_a_run_of_failures(monkeypatch):
    import asyncio
    from evoagent.cli import FailureBackoff
    slept = []

    async def fake_sleep(s):
        slept.append(s)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    outcomes = iter([RuntimeError] * 6 + ["ok", RuntimeError])

    async def flaky(job, wid):
        o = next(outcomes)
        if o is RuntimeError:
            raise RuntimeError("docker down")
        return o

    wrapped = FailureBackoff(flaky, after=4)

    async def go():
        results = []
        for _ in range(8):
            try:
                results.append(await wrapped(None, 0))
            except RuntimeError:
                results.append("fail")
        return results
    assert asyncio.run(go()) == ["fail"] * 6 + ["ok", "fail"]
    assert slept == [1.0, 2.0, 4.0]          # before jobs 5, 6 and 7; reset after a success
