"""The whole system on tasks/example: init-task, a 4-worker run with a scripted fake LLM in
real Docker sandboxes, status, and select."""
from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evoagent import cli
from evoagent.agent.prompts import RUNG_MESSAGES
from evoagent.llm.base import LLMResponse, ToolCall
from evoagent.sealed import SealedStore

from fixes import FULL_FIX

EXAMPLE = Path(__file__).resolve().parent.parent / "tasks" / "example"
# Fixes punctuation only: same search score as the full fix (1.0), half its holdout score.
PARTIAL_FIX = FULL_FIX.replace(r'''_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")''', r'''_WORD = re.compile(r"[a-z0-9']+")''') \
                      .replace("key=lambda kv: (-kv[1], kv[0])", "key=lambda kv: kv[1], reverse=True")
NOTES = {"tried": "t", "observed": "o", "why": "w", "next": "n"}
SCRIPTS = {
    "fixer": [[("run_visible_tests", {})], [("write_file", {"path": "textstats/core.py", "content": FULL_FIX})],
              [("run_visible_tests", {})], [("submit", {"notes": NOTES})]],
    "partial": [[("write_file", {"path": "textstats/core.py", "content": PARTIAL_FIX})], [("submit", {"notes": NOTES})]],
    "stuck": [[("bash", {"command": "python -c 'import nosuchmod'"})]] * 3 + [[("submit", {"notes": NOTES})]],
    "noop": [[("submit", {"notes": NOTES})]],
}


class ToyLLM:
    """A fake model for every worker at once: each job gets the next persona when it starts
    (keyed by its conversation), then plays that persona's script. Critic calls (no tools)
    get a clean verdict."""

    def __init__(self):
        self.started, self.persona, self.critic_calls, self.critic_saw = 0, {}, 0, ""

    async def complete(self, system, messages, tools):
        await asyncio.sleep(0.05)
        if not tools:
            self.critic_calls += 1
            self.critic_saw = messages[0]["content"][0]["text"]
            return LLMResponse('{"verdict": "clean", "evidence": []}', [], "end_turn",
                               {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}, 500, 20)
        if len(messages) == 1:  # a new job's first request
            self.persona[id(messages)] = list(SCRIPTS)[self.started % len(SCRIPTS)]
            self.started += 1
        name = self.persona[id(messages)]
        step = sum(m["role"] == "assistant" for m in messages)
        script = SCRIPTS[name]
        calls = [ToolCall(f"{name}-{step}-{i}", tool, args)
                 for i, (tool, args) in enumerate(script[min(step, len(script) - 1)])]
        content = [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in calls]
        return LLMResponse("", calls, "tool_use", {"role": "assistant", "content": content}, 1000, 50)


def max_concurrency(intervals) -> int:
    events = sorted([(s, 1) for s, e in intervals] + [(e, -1) for s, e in intervals])
    now = peak = 0
    for _, d in events:
        now += d
        peak = max(peak, now)
    return peak


def test_init_run_status_select_on_the_toy_task(tmp_path, docker_client, monkeypatch):
    runner = CliRunner()
    task = tmp_path / "example"
    shutil.copytree(EXAMPLE, task, ignore=shutil.ignore_patterns("split"))
    config = tmp_path / "config.yaml"
    # finalists: every 1.0 program, so the holdout must separate the full fix from the partial one.
    config.write_text(f"workers: 4\nbudget_s: 25\njob_timeout_s: 240\ncommand_timeout_s: 60\nmax_steps: 10\nfinalists: 100\n"
                      f"run_dir: {tmp_path / 'runs'}\nsandbox:\n  cpus: 1.0\n  memory: 1g\n")

    init = runner.invoke(cli.app, ["init-task", str(task), "--config", str(config)], catch_exceptions=False)
    assert init.exit_code == 0 and (task / "split" / "manifest.json").is_file()
    assert json.loads((task / "split" / "manifest.json").read_text()) == \
        json.loads((EXAMPLE / "split" / "manifest.json").read_text())

    llm = ToyLLM()
    monkeypatch.setattr(cli, "make_llm", lambda cfg: llm)
    run_dir = tmp_path / "run"
    run = runner.invoke(cli.app, ["run", str(task), "--config", str(config), "--run-dir", str(run_dir)],
                        catch_exceptions=False)
    assert run.exit_code == 0, run.output
    assert "Population:" in run.output and f"evoagent select {run_dir}" in run.output

    from evoagent.db import ProgramDB
    db = ProgramDB(run_dir / "programs.db")
    jobs = db.conn.execute("SELECT state, started_at, finished_at, error FROM jobs").fetchall()
    assert [j["error"] for j in jobs if j["state"] == "failed"] == []          # no job crashed
    assert len(jobs) >= 8 and all(j["state"] == "done" for j in jobs)
    assert max_concurrency([(j["started_at"], j["finished_at"]) for j in jobs]) == 4  # 4 jobs at once
    modes = [m for (m,) in db.conn.execute("SELECT mode FROM jobs ORDER BY id")]
    assert modes[:4] == ["draft"] * 4 and set(modes[4:]) <= {"refine", "rewrite", "crossover"}

    rungs = [json.loads(line) for p in (run_dir / "trajectories").glob("*.jsonl")
             for line in p.read_text().splitlines() if '"kind": "rung"' in line]
    assert any(r["rung"] == "DIAGNOSE" and r["message"] == RUNG_MESSAGES["DIAGNOSE"] for r in rungs)
    assert llm.critic_calls >= 1 and cli.load_task(task / "task.yaml").goal.strip() in llm.critic_saw
    audits = [json.loads(line) for line in (run_dir / "audits.jsonl").read_text().splitlines()]
    assert audits and all(a["verdict"] == "clean" for a in audits)

    status = runner.invoke(cli.app, ["status", str(run_dir)], catch_exceptions=False)
    print("\n$ evoagent status\n" + status.output)
    assert status.exit_code == 0
    assert "Jobs: 0 running" in status.output and "Plateau:" in status.output
    assert "Rejections:" in status.output and "Tokens: workers" in status.output

    select = runner.invoke(cli.app, ["select", str(run_dir)], catch_exceptions=False)
    print("$ evoagent select\n" + select.output)
    assert select.exit_code == 0, select.output
    winner_id = select.output.split("Winner: `")[1].split("`")[0]
    winner = db.get(winner_id)
    assert winner.search_score == 1.0 and "holdout score 1.0000" in select.output
    assert SealedStore(run_dir / "sealed.db").read([winner_id])[winner_id].pass_rate == 1.0  # holdout recorded
    assert (run_dir / "report.md").is_file()
    # The winner is the full fix, not the partial one that ties it on search.
    core = subprocess.run(["git", f"--git-dir={run_dir / 'snapshots.git'}", "show",
                           f"{winner.commit_sha}:textstats/core.py"], capture_output=True, text=True, check=True)
    assert core.stdout == FULL_FIX


def test_a_run_ends_at_its_spending_limit(tmp_path, docker_client, monkeypatch):
    class PricedToyLLM(ToyLLM):
        checked = False

        async def check(self):
            self.checked = True

        async def complete(self, *args):
            resp = await super().complete(*args)
            resp.cost_usd = 0.01
            return resp
    made = []
    monkeypatch.setattr(cli, "make_llm", lambda cfg: made.append(PricedToyLLM()) or made[-1])
    config = tmp_path / "config.yaml"
    config.write_text("workers: 2\nbudget_s: 600\njob_timeout_s: 240\nsandbox:\n  cpus: 1.0\n  memory: 1g\n")
    out = CliRunner().invoke(cli.app, ["run", str(EXAMPLE), "--config", str(config), "--spend-limit", "0.25",
                                       "--run-dir", str(tmp_path / "run")], catch_exceptions=False).output
    assert "spending limit $0.25" in out and "Stopped starting new attempts" in out
    assert " 0 running" in out and " 0 failed" in out
    spent = float(out.split("Spend: about $")[1].split()[0])
    assert 0.10 <= spent <= 0.25                           # workers and critic, from the logs
    # The pre-run check has its own client: sharing one sends the first real call twice.
    assert made[0].checked and made[0].started == 0 and made[1].started >= 3
