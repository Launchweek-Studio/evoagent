"""anthropic_client.py against a mocked HTTP transport, plus an opt-in live round trip."""
from __future__ import annotations

import asyncio
import json
import os

import anthropic
import httpx2
import pytest

from evoagent.agent.tools import TOOLS
from evoagent.llm.anthropic_client import FALLBACK_BETA, PRICES, AnthropicClient
from evoagent.llm.base import ToolCall

REPLY = {
    "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
    "stop_reason": "tool_use", "stop_sequence": None,
    "content": [
        {"type": "thinking", "thinking": "Run the tests first.", "signature": "sig-abc"},
        {"type": "text", "text": "Running the tests."},
        {"type": "tool_use", "id": "toolu_1", "name": "bash", "input": {"command": "pytest -q"}},
    ],
    "usage": {"input_tokens": 12, "output_tokens": 34,
              "cache_creation_input_tokens": 100, "cache_read_input_tokens": 2000},
}


def client_for(responses, sent, **kw) -> AnthropicClient:
    """Each request is recorded in `sent`; replies are popped from `responses`."""
    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        status, body = responses.pop(0)
        return httpx2.Response(status, json=body, headers={"retry-after-ms": "5"})
    sdk = anthropic.AsyncAnthropic(
        api_key="test-key", base_url="http://anthropic.test", max_retries=3,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)))
    return AnthropicClient(client=sdk, **kw)


def complete(client, messages=None):
    return asyncio.run(client.complete("SYSTEM", messages or [{"role": "user", "content": "go"}], TOOLS))


def test_request_shape_and_parsed_response():
    sent = []
    resp = complete(client_for([(200, REPLY)], sent))
    body = json.loads(sent[0].content)
    assert body["model"] == "claude-opus-5-5" and body["max_tokens"] == 16000
    assert body["system"] == [{"type": "text", "text": "SYSTEM", "cache_control": {"type": "ephemeral"}}]
    assert body["cache_control"] == {"type": "ephemeral"}                # automatic tail caching
    assert all(t["strict"] is True for t in body["tools"]) and [t["name"] for t in body["tools"]] == [t["name"] for t in TOOLS]
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert body["output_config"] == {"effort": "high"} and "tool_choice" not in body
    assert body["fallbacks"] == "default" and FALLBACK_BETA in sent[0].headers["anthropic-beta"]

    assert resp.tool_calls == [ToolCall("toolu_1", "bash", {"command": "pytest -q"})]
    assert resp.text == "Running the tests." and resp.reasoning == "Run the tests first."
    assert resp.stop_reason == "tool_use"
    assert (resp.tokens_in, resp.tokens_out, resp.cache_read) == (2112, 34, 2000)
    assert resp.cost_usd == pytest.approx((12 * 4 + 100 * 5 + 2000 * 0.2 + 34 * 20) / 1e6)
    # The assistant turn replays exactly what the API sent, signature included, and is JSON-safe.
    assert resp.assistant_message == {"role": "assistant", "content": REPLY["content"]}
    json.dumps(resp.assistant_message)


def test_backoff_retries_429_and_5xx_then_succeeds():
    sent = []
    err = {"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}}
    resp = complete(client_for([(429, err), (529, err), (500, err), (200, REPLY)], sent))
    assert len(sent) == 4 and resp.tool_calls[0].name == "bash"


def test_non_retryable_errors_raise_and_fallbacks_can_be_turned_off():
    sent = []
    bad = {"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}}
    with pytest.raises(anthropic.BadRequestError):
        complete(client_for([(400, bad)], sent))
    assert len(sent) == 1

    sent = []
    complete(client_for([(200, REPLY)], sent, fallbacks=None, effort="medium"))
    body = json.loads(sent[0].content)
    assert "fallbacks" not in body and FALLBACK_BETA not in sent[0].headers.get("anthropic-beta", "")
    assert body["output_config"] == {"effort": "medium"}


def test_fallback_iterations_are_all_counted_and_retries_default_to_eight(monkeypatch):
    reply = {**REPLY, "usage": {**REPLY["usage"], "iterations": [
        {"type": "message", "input_tokens": 5, "output_tokens": 7, "cache_creation_input_tokens": 0,
         "cache_read_input_tokens": 1000, "model": "claude-opus-5-5"},
        {"type": "fallback_message", "input_tokens": 12, "output_tokens": 34, "cache_creation_input_tokens": 100,
         "cache_read_input_tokens": 0, "model": "claude-opus-5"}]}}
    resp = complete(client_for([(200, reply)], []))
    assert (resp.tokens_in, resp.tokens_out, resp.cache_read) == (1117, 41, 1000)
    # Each attempt at its own model's price.
    assert resp.cost_usd == pytest.approx(((5 * 4 + 1000 * 0.2 + 7 * 20) + (12 * 5 + 100 * 6.25 + 34 * 25)) / 1e6)
    unlisted = complete(client_for([(200, {**REPLY, "model": "claude-next"})], []))
    fresh, write, read, out = max(PRICES.values())         # an unlisted fallback is charged at the dearest listed price
    assert unlisted.cost_usd == pytest.approx((12 * fresh + 100 * write + 2000 * read + 34 * out) / 1e6)
    us = complete(client_for([(200, {**REPLY, "usage": {**REPLY["usage"], "inference_geo": "us"}})], []))
    assert us.cost_usd == pytest.approx(1.1 * complete(client_for([(200, REPLY)], [])).cost_usd)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    assert AnthropicClient().client.max_retries == 8


@pytest.mark.skipif(os.environ.get("EVOAGENT_LIVE") != "1",
                    reason="live API call: set EVOAGENT_LIVE=1 and credentials to run (spends tokens)")
def test_live_round_trip_of_a_tool_call():
    client = AnthropicClient(max_tokens=4000, effort="low")
    msgs = [{"role": "user", "content": "Use the bash tool to run `echo hi`. Do nothing else."}]
    first = asyncio.run(client.complete("You are terse.", msgs, TOOLS))
    assert first.tool_calls and first.tool_calls[0].name == "bash" and first.tokens_in > 0
    msgs += [first.assistant_message,
             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": first.tool_calls[0].id,
                                           "content": "hi\n[exit code: 0 | wall time: 0.01s]"}]}]
    second = asyncio.run(client.complete("You are terse.", msgs, TOOLS))
    assert second.stop_reason in ("end_turn", "tool_use")
