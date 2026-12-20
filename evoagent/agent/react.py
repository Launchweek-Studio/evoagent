"""The ReAct loop and the worker that runs one job end to end.

ReActAgent: call the LLM, run its tool calls, feed every result to the StuckDetector,
append rung messages, warn once when time or money runs low, stop on submit, step cap,
deadline, spending limit or refusal. Every step goes to a trajectory JSONL file. Worker:
sandbox + parent checkout + context + ReActAgent + snapshot, returning the Candidate the
gate grades.
"""
from __future__ import annotations

import asyncio
import json
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import Config, TaskSpec
from ..llm.base import LLMClient, SpendLimitReached
from ..models import Candidate, Job, Mode
from ..sandbox.docker_sandbox import DockerSandbox
from ..snapshots import Snapshots
from .context import SYSTEM_PROMPT, build_context
from .prompts import RUNG_MESSAGES
from .stuck import StuckDetector
from .tools import NOTE_FIELDS, TOOLS, ToolBox

WORKDIR = "/work"
_NUDGE = "Keep working with the tools, and call submit with notes when you are done."
_LIMIT_WARNING = (
    "This attempt will be stopped soon: it is almost out of {what}. What is in /work at that moment is "
    "what gets graded, so first finish or undo the change you are in the middle of. Then call submit.")
_QUIET = ("read_file", "write_file")  # file contents are not command output: no error signatures


class Trajectory:
    """Append-only JSONL of reason / act / observe / rung steps, flushed per line."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("a", encoding="utf-8")

    def log(self, kind: str, step: int, **data: Any) -> None:
        self._f.write(json.dumps({"t": time.time(), "step": step, "kind": kind, **data}, default=str) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()


@dataclass
class AgentResult:
    notes: dict[str, str]
    submitted: bool
    stop: str          # submit | step_cap | deadline | spend_limit | refusal | no_tool_calls
    steps: int
    tokens_in: int
    tokens_out: int
    hot_file: str | None


def _result(call_id: str, text: str, is_error: bool = False) -> dict[str, Any]:
    block = {"type": "tool_result", "tool_use_id": call_id, "content": text or "(no output)"}
    if is_error:
        block["is_error"] = True
    return block


def _add_user(messages: list[dict[str, Any]], blocks: list[dict[str, Any]]) -> None:
    """Append a user turn, or extend the trailing one (after a dropped empty assistant turn):
    two user messages in a row can be a 400."""
    if messages[-1]["role"] == "user":
        messages[-1] = {**messages[-1], "content": [*messages[-1]["content"], *blocks]}
    else:
        messages.append({"role": "user", "content": blocks})


def _valid_notes(args: dict[str, Any]) -> dict[str, str] | None:
    notes = args.get("notes") if isinstance(args, dict) else None
    if isinstance(notes, dict) and all(isinstance(notes.get(k), str) for k in NOTE_FIELDS):
        return {k: notes[k] for k in NOTE_FIELDS}
    return None


class ReActAgent:
    def __init__(self, llm: LLMClient, toolbox, *, detector: StuckDetector, max_steps: int,
                 deadline: float, trajectory: Trajectory, system: str = SYSTEM_PROMPT,
                 tools: list[dict[str, Any]] = TOOLS):
        """`deadline` is a time.monotonic() value; no LLM call or command runs past it."""
        self.llm, self.toolbox, self.detector = llm, toolbox, detector
        self.max_steps, self.deadline, self.traj = max_steps, deadline, trajectory
        self.system, self.tools = system, tools

    async def run(self, context: str) -> AgentResult:
        # Append-only history: thinking blocks are only valid in an unedited conversation.
        messages: list[dict[str, Any]] = [{"role": "user", "content": [{"type": "text", "text": context}]}]
        tokens_in = tokens_out = idle = step = 0
        notes: dict[str, str] | None = None
        stop, last_text = "step_cap", ""
        warn_below, warned = 0.2 * (self.deadline - time.monotonic()), False
        state = move = None

        while step < self.max_steps:
            left = self.deadline - time.monotonic()
            if left <= 0:
                stop = "deadline"
                break
            what = "time" if left < warn_below else "money" if getattr(self.llm, "nearly_spent", False) else None
            if what and not warned:  # joins the user turn that has not been sent yet
                warned, msg = True, _LIMIT_WARNING.format(what=what)
                self.traj.log("limit_warning", step, message=msg)
                _add_user(messages, [{"type": "text", "text": msg}])
            step += 1
            try:
                resp = await asyncio.wait_for(self.llm.complete(self.system, messages, self.tools), left)
            except asyncio.TimeoutError:
                stop = "deadline"
                break
            except SpendLimitReached:  # the work so far is still graded
                stop = "spend_limit"
                break
            tokens_in, tokens_out = tokens_in + resp.tokens_in, tokens_out + resp.tokens_out
            last_text = resp.text or last_text
            self.traj.log("reason", step, text=resp.text, thinking=resp.reasoning,
                          stop_reason=resp.stop_reason, tokens_in=resp.tokens_in,
                          tokens_out=resp.tokens_out, cache_read=resp.cache_read,
                          cost_usd=resp.cost_usd, **resp.extra)
            if resp.assistant_message.get("content"):  # an empty assistant turn is a 400 on replay
                messages.append(resp.assistant_message)
            last_turn = step == self.max_steps - 1
            if resp.stop_reason == "refusal":  # a refusal can cut a tool call off mid-input
                stop = "refusal"
                break
            if not resp.tool_calls:
                idle += 1
                if idle >= 3:
                    stop = "no_tool_calls"
                    break
                text = self._rung_message("SUBMIT", step, reason="step cap") if last_turn else _NUDGE
                _add_user(messages, [{"type": "text", "text": text}])
                continue
            idle = 0

            results, reminders, out_of_time = [], [], False
            for call in resp.tool_calls:
                if notes is not None:
                    results.append(_result(call.id, "Not run: already submitted.", True))
                    continue
                if resp.stop_reason == "max_tokens":
                    results.append(_result(call.id, "Not run: the reply hit the output token limit, "
                                                    "so this call may be cut off. Use smaller steps.", True))
                    continue
                if call.name == "submit":  # accepted even when no time is left for commands
                    self.traj.log("act", step, tool=call.name, input=call.input)
                    notes = _valid_notes(call.input)
                    msg = "Submitted." if notes else "submit needs notes with string fields " + ", ".join(NOTE_FIELDS)
                    results.append(_result(call.id, msg, notes is None))
                    continue
                left = self.deadline - time.monotonic()
                if left < 1:
                    out_of_time = True
                    results.append(_result(call.id, "Not run: this attempt is out of time.", True))
                    continue
                self.traj.log("act", step, tool=call.name, input=call.input)
                # Until the warning is sent, a slow command may not use up the time it warns about.
                out = await self.toolbox.run(call.name, call.input,
                                             time_left=left if warned else left - warn_below / 2)
                ws, edited = await self.toolbox.workspace_state()
                self.traj.log("observe", step, tool=call.name, output=out.text, is_error=out.is_error,
                              exit_code=out.exit_code, wall_s=round(out.wall_s, 3),
                              workspace=ws, edited=edited)
                results.append(_result(call.id, out.text, out.is_error))
                # An unreadable workspace gets a unique hash, so it never counts as idle.
                ws = ws or f"unknown-{step}-{call.id}"
                # The detector gets the last move, not the state, so undoing an idea does not count
                # but repeating an edit or undo does. shortcut: a loop that leaves a different file
                # behind each time is missed; the step, time and spending limits end it.
                if ws != state:
                    move, state = f"{state}>{ws}", ws
                rung = self.detector.observe("" if call.name in _QUIET else out.text, move, edited)
                if rung is not None:  # after the warning, no order to stop editing or start a rewrite
                    reminders.append(self._rung_message("SUBMIT" if warned else rung.name, step))

            if notes is not None:
                stop = "submit"
                break
            if out_of_time:
                stop = "deadline"
                break
            if last_turn and RUNG_MESSAGES["SUBMIT"] not in reminders:  # unless a rung just said it
                reminders.append(self._rung_message("SUBMIT", step, reason="step cap"))
            _add_user(messages, results + [{"type": "text", "text": r} for r in reminders])

        if notes is None:
            notes = {"tried": last_text[-1500:] or "(no summary)",
                     "observed": f"The attempt ended without a submit call ({stop}).",
                     "why": "unknown", "next": "Read this attempt's trajectory before repeating it."}
        result = AgentResult(notes, stop == "submit", stop, step, tokens_in, tokens_out, self.detector.hot_file())
        self.traj.log("end", step, stop=stop, submitted=result.submitted, notes=notes,
                      tokens_in=tokens_in, tokens_out=tokens_out, hot_file=result.hot_file)
        return result

    def _rung_message(self, rung: str, step: int, **extra: Any) -> str:
        msg = RUNG_MESSAGES[rung].format(hot_file=self.detector.hot_file() or "the file you have edited most")
        self.traj.log("rung", step, rung=rung, message=msg, **extra)
        return msg


class Worker:
    """The Orchestrator's `run_agent(job, wid)`: one job, one sandbox, one snapshot."""

    def __init__(self, *, config: Config, task: TaskSpec, snapshots: Snapshots, llm: LLMClient,
                 run_dir: str | Path, db=None, sandbox_factory=DockerSandbox):
        self.config, self.task, self.snapshots, self.llm = config, task, snapshots, llm
        self.run_dir, self.db, self.sandbox_factory = Path(run_dir), db, sandbox_factory
        self.base_sha = snapshots.import_base(task.repo, task.base_ref)

    async def __call__(self, job: Job, wid: int) -> Candidate:
        cfg, sb = self.config, self.config.sandbox
        # Finish inside the orchestrator's job timeout, leaving time to copy out and snapshot.
        deadline = time.monotonic() + cfg.job_timeout_s - min(120.0, 0.2 * cfg.job_timeout_s)
        cand_id = uuid.uuid4().hex[:12]
        job_dir = self.run_dir / "jobs" / cand_id
        parents = list(job.parents)
        shas = [p.commit_sha for p in parents] or [self.base_sha]
        traj = Trajectory(self.run_dir / "trajectories" / f"{cand_id}.jsonl")
        box = self.sandbox_factory(
            sb.image, cpus=sb.cpus, memory=sb.memory, pids_limit=sb.pids_limit, network=sb.network,
            labels={"evoagent.worker": str(wid), "evoagent.job": str(job.id), "evoagent.candidate": cand_id})
        try:
            async with box:
                await box.copy_in(self.snapshots.checkout(shas[0], job_dir / "in"), WORKDIR)
                await box.copy_in(self.task.visible_tests_dir, "/visible_tests", uid=0)
                diffs: list[str] = []
                if job.mode is Mode.CROSSOVER and len(parents) == 2:
                    other = self.snapshots.checkout(shas[1], job_dir / "parent_b")
                    await box.copy_in(other, f"/parents/{parents[1].id}", uid=0)
                    ancestor = self.snapshots.merge_base(*shas) or self.base_sha
                    diffs = [self.snapshots.diff(ancestor, s) for s in shas]
                if self.task.install_cmd:
                    res = await box.exec(self.task.install_cmd, cfg.command_timeout_s,
                                         max_output=cfg.max_tool_output_chars)
                    traj.log("install", 0, output=res.render())
                    if res.exit_code != 0:
                        raise RuntimeError(f"install_cmd failed (network: {sb.network}): {res.render()[-2000:]}")
                if sb.network != "none":
                    await box.disconnect_network()  # the agent itself never has the network
                shell = await box.shell(max_output=cfg.max_tool_output_chars)
                try:
                    toolbox = ToolBox(box, shell, self.task.runner.visible,
                                      cmd_timeout_s=cfg.command_timeout_s, max_output=cfg.max_tool_output_chars)
                    await toolbox.init_workspace()
                    context = build_context(
                        task=self.task, mode=job.mode.value, parents=parents,
                        hot_file=parents[0].hot_file if parents else None, crossover_diffs=diffs,
                        regression_failures=self.db.regression_failures(parents[0].id) if self.db and parents else (),
                        population=self.db.scored_programs()[:3] if self.db else ())
                    traj.log("context", 0, mode=job.mode.value, parents=[p.id for p in parents], text=context)
                    agent = ReActAgent(self.llm, toolbox, detector=StuckDetector(**cfg.stuck.model_dump()),
                                       max_steps=cfg.max_steps, deadline=deadline, trajectory=traj)
                    result = await agent.run(context)
                finally:
                    await shell.close()
                refused = await box.copy_out(WORKDIR, job_dir / "out")
                if refused:
                    traj.log("copy_out", 0, refused_symlinks=refused)

            # Symlinks pointing outside /work never reach the host; such links keep the parent's version.
            sha = self.snapshots.commit(job_dir / "out", shas if job.mode is Mode.CROSSOVER else shas[:1],
                                        f"{cand_id} {job.mode.value}", ref=cand_id, keep=refused)
            # The gate grades a fresh checkout of the commit, so what is graded is what is stored.
            workspace = self.snapshots.checkout(sha, job_dir / "workspace")
        finally:
            traj.close()
            for scratch in ("in", "out", "parent_b"):
                shutil.rmtree(job_dir / scratch, ignore_errors=True)
        return Candidate(id=cand_id, workspace=str(workspace), commit_sha=sha,
                         trajectory_path=str(traj.path), notes=json.dumps(result.notes),
                         hot_file=result.hot_file, parent_ids=[p.id for p in parents],
                         # against the base, so protected-file edits inherited from a parent are flagged too
                         changed_paths=self.snapshots.changed_paths(self.base_sha, sha),
                         tokens_in=result.tokens_in, tokens_out=result.tokens_out)
