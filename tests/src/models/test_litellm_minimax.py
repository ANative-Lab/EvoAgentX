import json
import os

import httpx
import pytest

from evoagentx.models import LiteLLM, LiteLLMConfig

MODEL = "minimax/MiniMax-M4"


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_minimax_generation(monkeypatch, use_async):
    monkeypatch.setenv("MINIMAX_API_KEY", "environment-key")
    monkeypatch.delenv("MINIMAX_API_BASE", raising=False)
    seen = []

    def respond(request):
        seen.append(request)
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "test-response",
                "object": "chat.completion",
                "created": 1,
                "model": "MiniMax-M4",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    def send(self, request, **kwargs):
        return respond(request)

    async def async_send(self, request, **kwargs):
        return respond(request)

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(httpx.AsyncClient, "send", async_send)
    if use_async:
        llm = LiteLLM(
            config=LiteLLMConfig(
                model=MODEL,
                api_key="instance-key",
                api_base="https://api.minimax.cn/v1",
            )
        )
        result = await llm.async_generate(prompt="Hi")
        base, key = "https://api.minimax.cn/v1", "instance-key"
    else:
        llm = LiteLLM(config=LiteLLMConfig(model=MODEL))
        result = llm.generate(prompt="Hi")
        base, key = "https://api.minimax.io/v1", "environment-key"

    assert result.content == "Hello"
    (request,) = seen
    assert str(request.url) == f"{base}/chat/completions"
    assert request.headers["authorization"] == f"Bearer {key}"
    assert json.loads(request.content)["model"] == "MiniMax-M4"
    assert json.loads(request.content)["messages"][-1] == {
        "role": "user",
        "content": "Hi",
    }
    assert os.environ["MINIMAX_API_KEY"] == "environment-key"


def test_minimax_requires_its_own_credentials(monkeypatch):
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    with pytest.raises(ValueError, match="MINIMAX_API_KEY"):
        LiteLLM(config=LiteLLMConfig(model=MODEL))
