"""Test doubles shared by the ReAct and worker tests."""
from __future__ import annotations

import asyncio
import copy

from evoagent.agent.tools import ToolOutcome
from evoagent.llm.base import LLMResponse, ToolCall


def call(cid: str, name: str, args: dict | None = None) -> ToolCall:
    return ToolCall(cid, name, args or {})


NOTES = {"tried": "stripped punctuation in words()", "observed": "visible tests pass",
         "why": "split() kept punctuation attached", "next": "check unicode apostrophes"}


class ScriptedLLM:
    """Plays back a script: each turn is a list of ToolCalls, a string (text only), or a
    (stop_reason, [ToolCall...]) pair. Records every request's messages."""

    def __init__(self, turns, on_call=None):
        self.turns, self.on_call, self.requests = list(turns), on_call, []

    async def complete(self, system, messages, tools):
        self.requests.append(copy.deepcopy(messages))
        if self.on_call:
            await self.on_call(len(self.requests))
        turn = self.turns.pop(0)
        stop, calls = ("end_turn", []) if isinstance(turn, str) else turn if isinstance(turn, tuple) else ("tool_use", turn)
        content = [{"type": "text", "text": turn}] if isinstance(turn, str) else []
        content += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in calls]
        return LLMResponse(text=turn if isinstance(turn, str) else "", tool_calls=list(calls),
                           stop_reason=stop, assistant_message={"role": "assistant", "content": content},
                           tokens_in=10, tokens_out=2)


def tool_results(messages) -> dict[str, dict]:
    """tool_use_id -> tool_result block, across a whole history."""
    return {b["tool_use_id"]: b for m in messages if m["role"] == "user" and isinstance(m["content"], list)
            for b in m["content"] if b.get("type") == "tool_result"}


def texts(message) -> list[str]:
    return [b["text"] for b in message["content"] if b.get("type") == "text"]


class FakeToolBox:
    """`outputs` maps tool name -> output text; the workspace hash changes on write_file."""

    def __init__(self, outputs: dict[str, str] | None = None):
        self.outputs, self.ran, self._ws, self._edited = outputs or {}, [], 0, []

    async def run(self, name, args, time_left=None):
        self.ran.append((name, args))
        if name == "bash" and args.get("command", "").startswith("sleep "):
            await asyncio.sleep(float(args["command"].split()[1]))
        if name == "write_file":
            self._ws += 1
            self._edited = [args["path"]]
        return ToolOutcome(self.outputs.get(name, "ok\n[exit code: 0 | wall time: 0.01s]"), exit_code=0)

    async def workspace_state(self):
        edited, self._edited = self._edited, []
        return f"tree{self._ws}", edited
