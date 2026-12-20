"""react.py's loop logic with a scripted LLM and a fake toolbox (no Docker)."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

from evoagent.agent import react
from evoagent.agent.react import ReActAgent, Trajectory
from evoagent.agent.stuck import StuckDetector
from evoagent.agent.prompts import RUNG_MESSAGES
from evoagent.llm.base import SpendLimitReached
from helpers import NOTES, FakeToolBox, ScriptedLLM, call, texts, tool_results


def run_agent(tmp_path, turns, *, outputs=None, max_steps=10, seconds=60.0, llm=None, box=None):
    llm, box = llm or ScriptedLLM(turns), box or FakeToolBox(outputs)
    traj = Trajectory(tmp_path / "t.jsonl")
    agent = ReActAgent(llm, box, detector=StuckDetector(), max_steps=max_steps,
                       deadline=time.monotonic() + seconds, trajectory=traj)
    result = asyncio.run(agent.run("CONTEXT"))
    traj.close()
    rows = [json.loads(line) for line in (tmp_path / "t.jsonl").read_text().splitlines()]
    return result, llm, box, rows


def test_submit_ends_the_loop_with_notes_tokens_and_an_append_only_history(tmp_path):
    result, llm, box, rows = run_agent(tmp_path, [
        [call("a", "write_file", {"path": "m.py", "content": "x"})],
        [call("b", "bash", {"command": "pytest"}), call("c", "submit", {"notes": NOTES}),
         call("d", "bash", {"command": "echo late"})],
    ])
    assert result.submitted and result.stop == "submit" and result.notes == NOTES
    assert (result.steps, result.tokens_in, result.tokens_out) == (2, 20, 4)
    assert box.ran == [("write_file", {"path": "m.py", "content": "x"}), ("bash", {"command": "pytest"})]
    assert result.hot_file == "m.py"
    for before, after in zip(llm.requests, llm.requests[1:]):
        assert after[:len(before)] == before          # nothing earlier is ever edited
    assert [r["kind"] for r in rows] == ["reason", "act", "observe", "reason", "act", "observe", "act", "end"]
    assert rows[2]["edited"] == ["m.py"] and rows[-1]["stop"] == "submit"


def test_repeated_error_injects_the_diagnose_message(tmp_path):
    err = "Traceback...\nKeyError: 'k{}'\n[exit code: 1 | wall time: 0.10s]"
    turns = [[call(f"e{i}", "bash", {"command": "python run.py"})] for i in range(3)]
    turns.append([call("s", "submit", {"notes": NOTES})])
    result, llm, box, rows = run_agent(tmp_path, turns, outputs={"bash": err})
    # The tool results of the 3rd failure carry the DIAGNOSE message in the same user turn.
    third = llm.requests[3][-1]
    assert [b["tool_use_id"] for b in third["content"] if b["type"] == "tool_result"] == ["e2"]
    assert texts(third) == [RUNG_MESSAGES["DIAGNOSE"]]
    assert all(RUNG_MESSAGES["DIAGNOSE"] not in json.dumps(m) for m in llm.requests[2])
    assert [r["rung"] for r in rows if r["kind"] == "rung"] == ["DIAGNOSE"]


def test_step_cap_forces_submit_message_and_writes_fallback_notes(tmp_path):
    turns = [[call(f"x{i}", "write_file", {"path": f"f{i}.py", "content": "x"})] for i in range(3)]
    result, llm, box, rows = run_agent(tmp_path, turns, max_steps=3)
    assert not result.submitted and result.stop == "step_cap" and result.steps == 3
    assert texts(llm.requests[2][-1]) == [RUNG_MESSAGES["SUBMIT"]]  # sent before the last step
    assert "step_cap" in result.notes["observed"]
    assert rows[-1]["kind"] == "end" and rows[-1]["submitted"] is False


def test_text_only_turns_are_nudged_then_stopped(tmp_path):
    result, llm, box, rows = run_agent(tmp_path, ["thinking aloud", "still thinking", "done?"])
    assert result.stop == "no_tool_calls" and result.notes["tried"] == "done?"
    assert len(llm.requests) == 3 and "call submit" in texts(llm.requests[1][-1])[0]


def test_truncated_or_invalid_calls_are_not_run(tmp_path):
    result, llm, box, rows = run_agent(tmp_path, [
        ("max_tokens", [call("t", "write_file", {"path": "big.py", "content": "cut off"})]),
        [call("u", "submit", {"notes": {"tried": "only one field"}})],
        [call("v", "submit", {"notes": NOTES})],
    ])
    assert box.ran == [] and result.submitted
    seen = tool_results(llm.requests[-1])
    assert seen["t"]["is_error"] and "output token limit" in seen["t"]["content"]
    assert seen["u"]["is_error"] and "tried, observed, why, next" in seen["u"]["content"]


def test_refusal_stops_without_running_tools(tmp_path):
    result, llm, box, rows = run_agent(tmp_path, [("refusal", [call("r", "bash", {"command": "x"})])])
    assert result.stop == "refusal" and box.ran == [] and not result.submitted


def test_reading_code_full_of_error_names_is_not_a_repeated_failure(tmp_path):
    code = "def f():\n    raise ValueError('bad input')\n"
    turns = [[call(f"r{i}", "read_file", {"path": "m.py"})] for i in range(4)]
    result, llm, box, rows = run_agent(tmp_path, turns + [[call("s", "submit", {"notes": NOTES})]],
                                       outputs={"read_file": code})
    assert result.submitted and not [r for r in rows if r["kind"] == "rung"]


def test_text_only_second_to_last_turn_still_gets_the_step_cap_message(tmp_path):
    result, llm, box, rows = run_agent(tmp_path, [[call("a", "bash", {"command": "ls"})], "hmm", "ok"],
                                       max_steps=3)
    assert texts(llm.requests[2][-1]) == [RUNG_MESSAGES["SUBMIT"]]


def test_empty_assistant_turns_are_not_added_to_history(tmp_path):
    class EmptyThenSubmit(ScriptedLLM):
        async def complete(self, system, messages, tools):
            resp = await super().complete(system, messages, tools)
            if len(self.requests) == 1:
                resp.assistant_message["content"] = []
            return resp
    llm = EmptyThenSubmit(["", [call("s", "submit", {"notes": NOTES})]])
    result, llm, box, rows = run_agent(tmp_path, None, llm=llm)
    assert result.submitted
    roles = [m["role"] for m in llm.requests[1]]
    assert all(m["content"] for m in llm.requests[1]) and roles == ["user"]  # nudge merged, no user/user
    assert texts(llm.requests[1][0]) == ["CONTEXT", "Keep working with the tools, and call submit with notes when you are done."]


def test_deadline_stops_commands_and_slow_llm_calls(tmp_path):
    result, llm, box, rows = run_agent(tmp_path, [
        [call("a", "bash", {"command": "sleep 1.2"}), call("b", "bash", {"command": "echo late"})],
    ], seconds=1.5)
    assert result.stop == "deadline" and [a["command"] for _, a in box.ran] == ["sleep 1.2"]

    class Slow(ScriptedLLM):
        async def complete(self, *a):
            await asyncio.sleep(5)
    t0 = time.monotonic()
    result, *_ = run_agent(tmp_path / "slow", None, llm=Slow([]), seconds=0.3)
    assert result.stop == "deadline" and time.monotonic() - t0 < 2


def test_submit_is_accepted_after_the_deadline_for_commands(tmp_path):
    result, llm, box, rows = run_agent(tmp_path, [
        [call("a", "bash", {"command": "sleep 0.8"}), call("b", "bash", {"command": "echo no"}),
         call("s", "submit", {"notes": NOTES})],
    ], seconds=1.6)
    assert result.submitted and [a["command"] for _, a in box.ran] == ["sleep 0.8"]


def test_step_cap_message_is_sent_even_if_submit_rung_fired_earlier(tmp_path):
    err = "Traceback...\nKeyError: 'k'\n[exit code: 1 | wall time: 0.10s]"
    # Same error every step: DIAGNOSE at step 3, REWRITE at 6, SUBMIT at 9; the cap is 12.
    turns = [[call(f"e{i}", "bash", {"command": "x"})] for i in range(12)]
    result, llm, box, rows = run_agent(tmp_path, turns, outputs={"bash": err}, max_steps=12)
    submits = [r for r in rows if r["kind"] == "rung" and r["rung"] == "SUBMIT"]
    assert any(r.get("reason") == "step cap" for r in submits) and submits[0].get("reason") is None
    for msg in llm.requests[-1]:
        assert texts(msg).count(RUNG_MESSAGES["SUBMIT"]) <= 1 if msg["role"] == "user" else True


def test_the_worker_hands_the_gate_its_parents_and_changed_paths(tmp_path):
    """Worker without Docker: a fake sandbox that echoes /work back unchanged."""
    import shutil
    from evoagent.agent.react import Worker
    from evoagent.config import Config, load_task
    from evoagent.models import Job, Mode, Program
    from evoagent.sandbox.shell import ShellResult
    from evoagent.snapshots import Snapshots

    class FakeBox:
        def __init__(self, *a, **kw):
            self.work = None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def copy_in(self, src, dest, uid=None):
            if dest == "/work":
                self.work = src

        async def exec(self, cmd, timeout, **kw):
            return ShellResult("tree0\n", 0, 0.0)

        async def shell(self, max_output=8000):
            class Sh:
                async def close(self):
                    pass
            return Sh()

        async def copy_out(self, src, dest):
            shutil.copytree(self.work, dest)
            return []

    task = load_task(Path(__file__).resolve().parent.parent / "tasks" / "example" / "task.yaml")
    worker = Worker(config=Config(), task=task, snapshots=Snapshots(tmp_path / "snap.git"),
                    llm=ScriptedLLM([[call("s", "submit", {"notes": NOTES})]]),
                    run_dir=tmp_path / "run", sandbox_factory=FakeBox)
    parent = Program(id="par", parent_ids=[], mode="draft", status="scored", search_score=0.5,
                     commit_sha=worker.base_sha, trajectory_path="")
    cand = asyncio.run(worker(Job(3, Mode.REFINE, [parent]), 0))
    assert cand.parent_ids == ["par"] and cand.changed_paths == [] and json.loads(cand.notes) == NOTES


def test_the_spending_limit_ends_the_attempt_and_keeps_its_work(tmp_path):
    class SpentLLM(ScriptedLLM):
        async def complete(self, system, messages, tools):
            if len(messages) > 1:
                raise SpendLimitReached
            return await super().complete(system, messages, tools)
    llm = SpentLLM([[call("a", "write_file", {"path": "m.py", "content": "x"})]])
    result, _, box, rows = run_agent(tmp_path, None, llm=llm)
    assert result.stop == "spend_limit" and not result.submitted and "spend_limit" in result.notes["observed"]
    assert len(box.ran) == 1 and "cost_usd" in rows[0]    # returns normally, so the Worker snapshots and grades it


class LowLLM(ScriptedLLM):
    """Money runs low after `after` replies."""
    after = 1
    nearly_spent = property(lambda self: len(self.requests) >= self.after)


def test_a_worker_is_warned_once_when_money_runs_low(tmp_path):
    turns = [[call("a", "write_file", {"path": "m.py", "content": "x"})], "thinking aloud",
             [call("b", "write_file", {"path": "m.py", "content": "y"})], [call("s", "submit", {"notes": NOTES})]]
    low = LowLLM(turns)
    low.after = 2
    result, llm, box, rows = run_agent(tmp_path, None, llm=low)
    told = [[t for t in texts(m) if "almost out of money" in t] for m in llm.requests[-1] if m["role"] == "user"]
    assert [len(t) for t in told] == [0, 0, 1, 0] and result.submitted     # after the text-only turn, and only then
    assert [r["kind"] for r in rows].count("limit_warning") == 1
    for before, after in zip(llm.requests, llm.requests[1:]):
        assert after[:len(before)] == before          # it joins a turn that was not sent yet


def test_a_worker_is_warned_in_the_last_fifth_of_its_time(tmp_path, monkeypatch):
    skipped = [0.0]                                    # a clock that jumps ahead instead of sleeping
    monkeypatch.setattr(react, "time", SimpleNamespace(time=time.time, monotonic=lambda: time.monotonic() + skipped[0]))

    class ClockBox(FakeToolBox):
        async def run(self, name, args, time_left=None):
            skipped[0] += args["seconds"]
            return await super().run(name, args)
    turns = [[call("a", "bash", {"seconds": 78})], [call("b", "bash", {"seconds": 4})], [call("s", "submit", {"notes": NOTES})]]
    result, llm, box, rows = run_agent(tmp_path, turns, seconds=100, box=ClockBox())    # 22%, then 18% left
    assert texts(llm.requests[1][-1]) == [] and "almost out of time" in texts(llm.requests[2][-1])[0]
    assert result.submitted


def test_after_the_warning_a_stuck_worker_is_only_told_to_submit(tmp_path):
    err = "Traceback...\nKeyError: 'k'\n[exit code: 1 | wall time: 0.10s]"
    turns = [[call(f"e{i}", "bash", {"command": "x"})] for i in range(6)] + [[call("s", "submit", {"notes": NOTES})]]
    *_, rows = run_agent(tmp_path, None, llm=LowLLM(turns), outputs={"bash": err})
    assert [r["rung"] for r in rows if r["kind"] == "rung"] == ["SUBMIT", "SUBMIT"]


def test_a_slow_command_cannot_use_up_the_time_the_warning_is_about(tmp_path):
    class TimedBox(FakeToolBox):
        given = []

        async def run(self, name, args, time_left=None):
            self.given.append(time_left)
            return await super().run(name, args)
    turns = [[call("a", "bash", {"command": "x"})], [call("b", "bash", {"command": "x"})], [call("s", "submit", {"notes": NOTES})]]
    run_agent(tmp_path, None, llm=LowLLM(turns), seconds=100, box=TimedBox())
    before, after = TimedBox.given                     # the warning comes between the two
    assert 85 < before <= 90 and 95 < after <= 100


class StateBox(FakeToolBox):
    """The workspace state is whatever was written last; "?" stands for one that cannot be read."""
    async def workspace_state(self):
        state = [args["content"] for name, args in self.ran if name == "write_file"][-1]
        return (None, []) if state == "?" else (state, ["m.py"])


def rungs_for(tmp_path, states):
    """Each state is written, then tested. Returns every rung with the number of the write it came after."""
    turns = [[c] for i, s in enumerate(states) for c in (call(f"w{i}", "write_file", {"path": "m.py", "content": s}),
                                                         call(f"t{i}", "run_visible_tests"))]
    *_, rows = run_agent(tmp_path, turns + [[call("s", "submit", {"notes": NOTES})]], max_steps=40, box=StateBox())
    return [(r["rung"], (r["step"] + 1) // 2) for r in rows if r["kind"] == "rung"]


def test_undoing_ideas_that_did_not_work_is_not_being_stuck(tmp_path):
    assert rungs_for(tmp_path, ["base", "i1", "base", "i2", "base", "i3", "base", "i4", "base"]) == []
    # An idea spread over two files, undone one file at a time.
    assert rungs_for(tmp_path / "two", ["base", "a", "ab", "a", "base", "c", "cd", "c", "base"]) == []
    assert rungs_for(tmp_path / "unreadable", ["base"] + ["?"] * 8) == []


def test_repeating_the_same_edit_and_undo_is_still_being_stuck(tmp_path):
    assert rungs_for(tmp_path, ["base", "i1"] * 5) == [("DIAGNOSE", 5), ("REWRITE", 7), ("SUBMIT", 9)]
