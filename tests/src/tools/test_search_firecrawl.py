from unittest.mock import MagicMock, patch

import pytest
import requests

from evoagentx.tools import FirecrawlSearchToolkit
from evoagentx.tools.search_firecrawl import SearchFirecrawl


def _mock_response(payload, status_code=200):
    response = MagicMock()
    response.status_code = status_code
    response.json.return_value = payload
    if status_code >= 400:
        response.raise_for_status.side_effect = requests.HTTPError(
            f"{status_code} Client Error", response=response
        )
    else:
        response.raise_for_status.return_value = None
    return response


@patch("evoagentx.tools.search_firecrawl.requests.post")
def test_search_builds_request_and_parses_web_and_news(mock_post):
    mock_post.return_value = _mock_response({
        "success": True,
        "data": {
            "web": [
                {
                    "url": "https://example.com/a",
                    "title": "Page A",
                    "description": "Snippet A",
                    "markdown": "# Page A\n\none two three four five",
                },
                {"url": "https://example.com/b", "title": "Page B", "description": "Snippet B"},
            ],
            "news": [
                {"url": "https://example.com/n", "title": "News", "snippet": "News snippet", "date": "1 day ago"},
            ],
        },
    })

    search = SearchFirecrawl(api_key="fc-test", num_search_pages=3)
    result = search.search(
        query="agents",
        sources=["web", "news"],
        scrape_content=True,
        max_content_words=3,
        tbs="qdr:w",
    )

    assert result["error"] is None
    assert [r["type"] for r in result["results"]] == ["web", "web", "news"]
    assert result["results"][0]["content"] == "# Page A ..."
    assert result["results"][1]["content"] == "Snippet B"
    assert result["results"][2]["date"] == "1 day ago"

    args, kwargs = mock_post.call_args
    assert args[0] == "https://api.firecrawl.dev/v2/search"
    assert kwargs["headers"]["Authorization"] == "Bearer fc-test"
    body = kwargs["json"]
    assert body["query"] == "agents"
    assert body["limit"] == 3
    assert body["sources"] == ["web", "news"]
    assert body["scrapeOptions"]["formats"] == ["markdown"]
    assert body["tbs"] == "qdr:w"
    assert body["origin"] == "evoagentx"


@patch("evoagentx.tools.search_firecrawl.requests.post")
def test_search_defaults_to_web_snippets(mock_post):
    mock_post.return_value = _mock_response({"success": True, "data": {"web": []}})

    SearchFirecrawl(api_key="fc-test").search(query="agents")

    body = mock_post.call_args.kwargs["json"]
    assert body["sources"] == ["web"]
    assert "scrapeOptions" not in body


@pytest.mark.parametrize("status_code, expected", [
    (401, "Invalid or missing Firecrawl API key"),
    (402, "insufficient credits"),
    (429, "rate limit exceeded"),
])
@patch("evoagentx.tools.search_firecrawl.requests.post")
def test_search_reports_http_errors(mock_post, status_code, expected):
    mock_post.return_value = _mock_response({"success": False, "error": "Error"}, status_code=status_code)

    result = SearchFirecrawl(api_key="fc-test").search(query="agents")

    assert result["results"] == []
    assert expected in result["error"]


@patch("evoagentx.tools.search_firecrawl.requests.post")
def test_search_includes_api_error_details(mock_post):
    mock_post.return_value = _mock_response(
        {"success": False, "error": "Bad Request", "details": "limit must be at most 100"},
        status_code=400,
    )

    result = SearchFirecrawl(api_key="fc-test").search(query="agents", num_search_pages=500)

    assert result["results"] == []
    assert "(400)" in result["error"]
    assert "limit must be at most 100" in result["error"]


@patch("evoagentx.tools.search_firecrawl.requests.post")
def test_search_validates_query_and_sources(mock_post):
    search = SearchFirecrawl(api_key="fc-test")

    assert "must not be empty" in search.search(query="  ")["error"]
    assert "Unsupported sources" in search.search(query="agents", sources=["images"])["error"]
    mock_post.assert_not_called()


def test_search_without_api_key_returns_error(monkeypatch):
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)

    result = SearchFirecrawl().search(query="agents")

    assert result["results"] == []
    assert "FIRECRAWL_API_KEY" in result["error"]


@patch("evoagentx.tools.search_firecrawl.requests.post")
def test_toolkit_tool_parses_comma_separated_sources(mock_post):
    mock_post.return_value = _mock_response({"success": True, "data": {}})

    toolkit = FirecrawlSearchToolkit(api_key="fc-test")
    tool = toolkit.get_tool("firecrawl_search")
    result = tool(query="agents", sources="web, news")

    assert result == {"results": [], "error": None}
    assert mock_post.call_args.kwargs["json"]["sources"] == ["web", "news"]
