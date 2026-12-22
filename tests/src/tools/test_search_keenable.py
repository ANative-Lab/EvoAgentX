from unittest.mock import MagicMock, patch
import requests

from evoagentx.tools.search_keenable import (
    KeenableSearchTool,
    KeenableSearchToolkit,
    SearchKeenable,
)


def test_missing_api_key_returns_error(monkeypatch):
    monkeypatch.delenv("KEENABLE_API_KEY", raising=False)
    searcher = SearchKeenable(api_key="")
    res = searcher.search("agent frameworks")
    assert res["results"] == []
    assert "KEENABLE_API_KEY" in res["error"]


def test_search_success_and_snippet_mapping():
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "query": "agent frameworks",
        "mode": "pro",
        "results": [
            {
                "title": "EvoAgentX",
                "url": "https://example.com/evoagentx",
                "snippet": "one two three four five",
                "published_at": "2026-10-30T00:00:00Z",
            }
        ],
    }

    with patch("evoagentx.tools.search_keenable.requests.post", return_value=mock_resp) as mock_post:
        toolkit = KeenableSearchToolkit(api_key="kn_test_key", num_search_pages=5)
        tool = toolkit.get_tools()[0]
        assert isinstance(tool, KeenableSearchTool)
        res = tool(
            query="agent frameworks",
            max_content_words=3,
            mode="realtime",
            exclude_domains="pinterest.com, spam.example",
        )

    assert res["error"] is None
    assert len(res["results"]) == 1
    assert res["results"][0]["title"] == "EvoAgentX"
    assert res["results"][0]["url"] == "https://example.com/evoagentx"
    assert res["results"][0]["snippet"] == "one two three..."
    assert res["results"][0]["published_at"] == "2026-10-30T00:00:00Z"

    _, kwargs = mock_post.call_args
    assert kwargs["headers"]["Authorization"] == "Bearer kn_test_key"
    assert kwargs["json"]["max_results"] == 5
    assert kwargs["json"]["mode"] == "realtime"
    assert kwargs["json"]["exclude_domains"] == ["pinterest.com", "spam.example"]


def test_search_http_error():
    mock_resp = MagicMock()
    mock_resp.status_code = 401
    http_err = requests.HTTPError("401 Unauthorized", response=mock_resp)
    mock_resp.raise_for_status.side_effect = http_err

    with patch("evoagentx.tools.search_keenable.requests.post", return_value=mock_resp):
        searcher = SearchKeenable(api_key="bad_key")
        res = searcher.search("test")

    assert res["results"] == []
    assert "401" in res["error"]
