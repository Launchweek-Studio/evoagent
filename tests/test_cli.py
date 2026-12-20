"""cli.py without Docker: status and select on a fixture run directory."""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from evoagent import cli
from evoagent.cli import SpendLimit, app
from evoagent.config import Config
from evoagent.db import ProgramDB
from evoagent.evaluation.gate_checks import SuiteResult
from evoagent.llm.base import LLMResponse, SpendLimitReached
from evoagent.models import Candidate, EvalResult, Job, Mode
from evoagent.scheduler import Orchestrator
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
    assert "Spend:" not in text                       # this run recorded no costs: not shown as $0.00


def test_status_shows_worker_and_critic_spend_against_the_limit(tmp_path):
    run = fixture_run(tmp_path)
    for path, cost in [*((p, 0.5) for p in (run / "trajectories").iterdir()), (run / "audits.jsonl", 0.25)]:
        first, *rest = path.read_text().splitlines()
        path.write_text("\n".join([json.dumps({**json.loads(first), "cost_usd": cost}), *rest]) + "\n")
    assert "Spend: about $3.25 at list prices; limit $10.00" in runner.invoke(app, ["status", str(run)]).output
    (run / "run.json").write_text((run / "run.json").read_text().replace("claude-opus-5-5", "claude-next"))
    assert "Spend:" not in runner.invoke(app, ["status", str(run)]).output      # no list price: no made-up figure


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


class PricedLLM:
    async def complete(self, system, messages, tools):
        await asyncio.sleep(0.001)
        return LLMResponse("", [], "end_turn", {}, cost_usd=0.05)


def limited_run(tmp_path, calls, limit, workers):
    """The real dispatcher and database; each attempt makes `calls` worker calls and one audit."""
    llm, db, stopped = SpendLimit(PricedLLM(), limit, workers), ProgramDB(tmp_path / "p.db"), []

    async def attempt(job, wid):
        try:
            for i in range(calls):
                await llm.complete("", [{}] * (2 * i + 1), ["tool"])
        except SpendLimitReached:                          # as ReActAgent does
            stopped.append(job.id)
        return Candidate(id=f"p{job.id}", workspace="", commit_sha="0", trajectory_path="")

    class Gate:
        async def evaluate(self, cand):
            await llm.complete("", [{}], [])
            return EvalResult("scored", 1.0)
    llm.orch = Orchestrator(db, attempt, Gate(), workers, budget_s=30, job_timeout_s=30)
    asyncio.run(asyncio.wait_for(llm.orch.run(), 20))      # ends on the limit, not the budget
    return llm, [s for (s,) in db.conn.execute("SELECT state FROM jobs")], stopped


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_the_spending_limit_stops_new_attempts_in_time_for_the_running_ones_to_finish(tmp_path, workers):
    llm, jobs, stopped = limited_run(tmp_path, calls=3, limit=4.2, workers=workers)    # $0.20 an attempt
    assert stopped == [] and set(jobs) == {"done"} and llm.notice().startswith("Stopped starting new attempts")
    assert 4.2 - 0.2 * (workers + 1) <= llm.spent <= 4.2 + 1e-9
    assert llm.spent == pytest.approx(0.2 * len(jobs))      # every audit counted


def test_a_runaway_attempt_is_cut_at_the_limit_and_still_audited(tmp_path):
    llm, jobs, stopped = limited_run(tmp_path, calls=10**6, limit=1.0, workers=2)
    assert sorted(stopped) == [1, 2] and jobs == ["done", "done"]
    assert 1.0 <= llm.spent <= 1.0 + 0.05 + 2 * 0.05 + 1e-9    # one call in flight, then two audits
    assert "stopped early" in llm.notice()


@pytest.mark.parametrize("workers", [1, 3])
def test_workers_are_told_the_money_is_low_about_four_calls_before_it_runs_out(workers):
    llm = SpendLimit(PricedLLM(), 2.0, workers)                 # $0.05 a call
    llm.orch = SimpleNamespace(deadline=time.monotonic() + 60)
    calls, warned_at = 0, None
    with pytest.raises(SpendLimitReached):
        while True:
            warned_at = calls if warned_at is None and llm.nearly_spent else warned_at
            asyncio.run(llm.complete("", [{}] * (1 if calls < workers else 3), ["tool"]))
            calls += 1
    assert 4 * workers - 1 <= calls - warned_at <= 4 * workers


def test_a_failed_first_call_does_not_make_attempts_look_cheaper():
    class Down:
        async def complete(self, *args):
            raise RuntimeError("overloaded")
    llm = SpendLimit(Down(), 1.0, 1)
    with pytest.raises(RuntimeError):
        asyncio.run(llm.complete("", [{}], ["tool"]))
    assert llm.attempts == 0


@pytest.mark.parametrize("time_left, blamed", [(60, True), (-1, False)])
def test_the_limit_is_not_blamed_when_the_time_budget_ended_the_run(time_left, blamed):
    llm = SpendLimit(PricedLLM(), 0.06, 1)
    llm.orch = SimpleNamespace(deadline=time.monotonic() + time_left)
    asyncio.run(llm.complete("", [{}], ["tool"]))
    assert bool(llm.notice()) is blamed and llm.orch.deadline == 0.0


def test_run_refuses_a_limit_it_cannot_keep(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "make_llm", lambda cfg: PricedLLM())
    example = cli.Path(__file__).resolve().parent.parent / "tasks" / "example"
    zero = runner.invoke(app, ["run", str(example), "--spend-limit", "0", "--run-dir", str(tmp_path / "r")])
    assert zero.exit_code == 2 and "spend_limit_usd" in zero.output
    (tmp_path / "c.yaml").write_text("llm: {model: claude-next}\n")
    unpriced = runner.invoke(app, ["run", str(example), "-c", str(tmp_path / "c.yaml"), "--run-dir", str(tmp_path / "r")])
    assert unpriced.exit_code == 2 and "no price is listed" in unpriced.output and not (tmp_path / "r").exists()


def test_null_turns_the_limit_off_even_for_a_model_without_a_price(tmp_path, monkeypatch):
    (tmp_path / "c.yaml").write_text("spend_limit_usd: null\nllm: {model: claude-next}\n")
    cfg = cli.load_config(tmp_path / "c.yaml")
    image = SimpleNamespace(images=SimpleNamespace(get=lambda name: None))
    monkeypatch.setattr(cli, "docker_client", lambda: image)
    assert cfg.spend_limit_usd is None and cli._limit(cfg) == "none"
    cli._preflight(cfg, PricedLLM())                        # does not raise
