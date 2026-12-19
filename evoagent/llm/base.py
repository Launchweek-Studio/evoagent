"""The LLM interface the ReAct loop talks to.

Messages use the Anthropic Messages API shape (user / assistant turns of content blocks:
text, tool_use, tool_result); another provider's adapter translates to and from it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    stop_reason: str                  # end_turn | tool_use | max_tokens | refusal | ...
    assistant_message: dict[str, Any]  # the provider's own assistant turn, appended to history unchanged
    tokens_in: int = 0                # all input tokens, cached or not
    tokens_out: int = 0
    cache_read: int = 0
    cost_usd: float = 0.0             # at list prices
    reasoning: str = ""               # thinking summary, for the trajectory log
    extra: dict[str, Any] = field(default_factory=dict)


class SpendLimitReached(Exception):
    """Raised instead of making a call once the run's spending limit is used up."""


class LLMClient(Protocol):
    async def complete(self, system: str, messages: list[dict[str, Any]],
                       tools: list[dict[str, Any]]) -> LLMResponse: ...
