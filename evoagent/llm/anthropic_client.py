"""Messages API adapter: tool use, backoff, token accounting and prompt caching."""
from __future__ import annotations

from typing import Any

import anthropic

from .base import LLMResponse, ToolCall

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicClient:
    """Backoff on 429, 5xx and connection errors is the SDK's own exponential retry,
    raised to `max_retries`. Caching: an explicit breakpoint on the system prompt (tools
    render before it, so both are cached, and they are identical for every job) plus
    top-level automatic caching, which moves forward with the growing trajectory and so
    covers the job context in the first user message."""

    def __init__(self, model: str = "claude-opus-5-5", *, max_tokens: int = 16000,
                 effort: str = "high", max_retries: int = 8, fallbacks: str | None = "default",
                 client: anthropic.AsyncAnthropic | None = None):
        self.model, self.max_tokens, self.effort, self.fallbacks = model, max_tokens, effort, fallbacks
        self.client = client or anthropic.AsyncAnthropic(max_retries=max_retries)

    async def check(self) -> None:
        """Fail fast on missing credentials or an unknown model (the Models API costs no tokens)."""
        await self.client.models.retrieve(self.model)

    async def complete(self, system: str, messages: list[dict[str, Any]],
                       tools: list[dict[str, Any]]) -> LLMResponse:
        params: dict[str, Any] = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=messages,
            thinking={"type": "adaptive", "display": "summarized"},  # summaries go to the trajectory
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},
        )
        if tools:  # the critic sends none
            params["tools"] = [{**t, "strict": True} for t in tools]
        if self.fallbacks:  # a refused turn is re-run on a fallback model inside the same call
            resp = await self.client.beta.messages.create(
                **params, betas=[FALLBACK_BETA], fallbacks=self.fallbacks)
        else:
            resp = await self.client.messages.create(**params)

        text, reasoning, calls = [], [], []
        for b in resp.content:
            if b.type == "text":
                text.append(b.text)
            elif b.type == "thinking":
                reasoning.append(b.thinking)
            elif b.type == "tool_use":
                calls.append(ToolCall(b.id, b.name, dict(b.input)))
        # A server-side fallback bills each model's attempt as its own iteration.
        u = resp.usage
        runs = [i for i in (getattr(u, "iterations", None) or [])
                if i.type in ("message", "fallback_message")] or [u]
        cache_read = sum(r.cache_read_input_tokens or 0 for r in runs)
        return LLMResponse(
            text="\n".join(text),
            tool_calls=calls,
            stop_reason=resp.stop_reason or "",
            # Exactly the fields the API returned, thinking signatures and fallback blocks
            # included: the history must be replayed unchanged.
            assistant_message={"role": "assistant", "content": [b.to_dict() for b in resp.content]},
            tokens_in=sum(r.input_tokens + (r.cache_creation_input_tokens or 0) for r in runs) + cache_read,
            tokens_out=sum(r.output_tokens for r in runs),
            cache_read=cache_read,
            reasoning="\n".join(r for r in reasoning if r),
            extra={"model": resp.model, "request_id": resp._request_id},
        )
