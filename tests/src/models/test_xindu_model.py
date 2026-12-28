"""Offline tests for the Xindu Chat Completions adapter."""

import json

import httpx
import pytest

from evoagentx.core.registry import MODEL_REGISTRY
from evoagentx.models import XinduConfig, XinduLLM
from evoagentx.models.model_utils import cost_manager, create_llm_instance
from tests.src.models.mock_response import (
    get_openai_chat_completion,
    get_openai_stream_chunks,
)

MODEL = "claude-opus-5-6"


@pytest.mark.parametrize("key", [None, "", "   "])
def test_xindu_requires_its_own_key(monkeypatch, key):
    """Reject missing or blank credentials before the SDK can use OpenAI's key."""
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    with pytest.raises(ValueError, match="xindu_key"):
        XinduLLM(config=XinduConfig(model=MODEL, xindu_key=key))


@pytest.mark.parametrize("stream", [False, True])
async def test_xindu_chat_completions(mocker, stream):
    """Exercise sync JSON and async SSE through the SDK with no network access."""
    config = XinduConfig(model=MODEL, xindu_key=" mock-key ", stream=stream)
    assert MODEL_REGISTRY.get_model_config("xindu") is XinduConfig
    assert MODEL_REGISTRY.get_model("xindu") is XinduLLM
    llm = create_llm_instance(config)
    assert isinstance(llm, XinduLLM)
    update_cost = mocker.patch.object(cost_manager, "update_cost")

    if stream:
        events = "".join(
            f"data: {chunk.model_dump_json()}\n\n"
            for chunk in get_openai_stream_chunks()
        )
        send = mocker.patch(
            "httpx.AsyncHTTPTransport.handle_async_request",
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=events + "data: [DONE]\n\n",
            ),
        )
        try:
            result = await llm.async_generate(prompt="Hello")
        finally:
            await llm.close_async_client()
        assert result.content == "Paris"
    else:
        send = mocker.patch(
            "httpx.HTTPTransport.handle_request",
            return_value=httpx.Response(
                200, json=get_openai_chat_completion().model_dump()
            ),
        )
        try:
            result = llm.generate(prompt="Hello")
        finally:
            llm.close_client()
        assert result.content == "Beijing"

    send.assert_called_once()
    request = send.call_args.args[0]
    assert request.method == "POST"
    assert str(request.url) == "https://xindu.xyz/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer mock-key"
    body = json.loads(request.content)
    assert body["model"] == MODEL
    assert body["messages"] == [{"role": "user", "content": "Hello"}]
    assert "mock-key" not in request.content.decode()
    if stream:
        assert body["stream_options"] == {"include_usage": True}
    update_cost.assert_called_once()
    cost = update_cost.call_args.kwargs["cost"]
    assert (cost.input_tokens, cost.output_tokens, cost.cost) == (22, 1, 0.0)
