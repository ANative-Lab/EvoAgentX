from unittest.mock import MagicMock, patch

from evoagentx.tools.search_specstream import SearchSpecStream, SpecStreamSearchToolkit


def _response(status_code=200, body=None):
    response = MagicMock()
    response.status_code = status_code
    response.json.return_value = body or {}
    response.raise_for_status.return_value = None
    return response


def test_search_maps_sources_and_highlights():
    body = {"data": {
        "sources": [
            {"title": "Page A", "url": "https://a.example", "snippet": "snippet a", "highlights": ["first", "second"]},
            {"title": "Page B", "url": "https://b.example", "snippet": "snippet b"},
            {"title": "No url"},
        ],
        "answer": None,
    }}
    search = SearchSpecStream(api_key="key")
    with patch("evoagentx.tools.search_specstream.requests.get", return_value=_response(body=body)) as get:
        result = search.search("query", num_search_pages=5)

    assert result["error"] is None
    assert result["results"] == [
        {"title": "Page A", "content": "first\nsecond", "url": "https://a.example"},
        {"title": "Page B", "content": "snippet b", "url": "https://b.example"},
    ]
    args, kwargs = get.call_args
    assert args[0] == "https://api.specstream.ai/v1/web-search"
    assert kwargs["headers"] == {"Authorization": "Bearer key"}
    assert kwargs["params"] == {"q": "query", "num": 5, "speed": "fast", "passages": "true"}


def test_search_truncates_content():
    body = {"data": {"sources": [{"title": "A", "url": "https://a.example", "highlights": ["one two three four"]}]}}
    search = SearchSpecStream(api_key="key", max_content_words=2)
    with patch("evoagentx.tools.search_specstream.requests.get", return_value=_response(body=body)):
        result = search.search("query")
    assert result["results"][0]["content"].startswith("one two")
    assert "four" not in result["results"][0]["content"]


def test_search_without_key_returns_error(monkeypatch):
    monkeypatch.delenv("SPECSTREAM_API_KEY", raising=False)
    search = SearchSpecStream(api_key=None)
    with patch("evoagentx.tools.search_specstream.requests.get") as get:
        result = search.search("query")
    assert result["results"] == []
    assert "SPECSTREAM_API_KEY" in result["error"]
    get.assert_not_called()


def test_search_reports_auth_and_rate_limit_errors():
    search = SearchSpecStream(api_key="key")
    with patch("evoagentx.tools.search_specstream.requests.get", return_value=_response(status_code=401)):
        assert "API key" in search.search("query")["error"]
    with patch("evoagentx.tools.search_specstream.requests.get", return_value=_response(status_code=429)):
        assert "rate limit" in search.search("query")["error"]


def test_toolkit_exposes_search_tool():
    toolkit = SpecStreamSearchToolkit(api_key="key")
    tool = toolkit.get_tool("specstream_search")
    body = {"data": {"sources": [{"title": "A", "url": "https://a.example", "snippet": "s"}]}}
    with patch("evoagentx.tools.search_specstream.requests.get", return_value=_response(body=body)):
        result = tool(query="query")
    assert result["results"][0]["url"] == "https://a.example"


def test_search_without_data_envelope_returns_no_results():
    search = SearchSpecStream(api_key="key")
    with patch("evoagentx.tools.search_specstream.requests.get", return_value=_response(body={"error": {"code": "x", "message": "m"}})):
        result = search.search("query")
    assert result["results"] == []
