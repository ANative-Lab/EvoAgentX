"""Optional Context.dev search with query-relevant Highlights."""

import json
import os
from typing import Any
from urllib.parse import unquote, urlsplit

import requests
from pydantic import PrivateAttr

from .search_base import SearchBase
from .tool import Tool, Toolkit


class SearchContext(SearchBase):
    """Search Context.dev without adding credentials to saved module data."""

    _api_key: Any = PrivateAttr(default=None)

    def __init__(self, api_key: str | None = None, **kwargs):
        """Initialize search; defaults and content limits follow SearchBase.

        Args:
            api_key: API key, or use CONTEXT_DEV_API_KEY.
            **kwargs: SearchBase options, including num_search_pages and max_content_words.
        """
        super().__init__(name=kwargs.pop("name", "SearchContext"), **kwargs)
        self._api_key = (
            api_key if api_key is not None else os.getenv("CONTEXT_DEV_API_KEY")
        )

    def search(
        self,
        query: str,
        num_search_pages: int | None = None,
        max_content_words: int | None = None,
    ) -> dict[str, Any]:
        """Return titles, source URLs and Highlights in the normal search shape.

        Args:
            query: Search query of 1 to 500 characters.
            num_search_pages: Result count from 1 to 100, or the configured default.
            max_content_words: Positive word limit, or the configured default.

        Returns:
            Results and a fixed error message on failure; descriptions are labelled
            when Highlights are unavailable. Requests use 30-second connect/read
            timeouts, not a whole-response deadline. No page scraping is performed.
        """
        count = self.num_search_pages if num_search_pages is None else num_search_pages
        words = (
            self.max_content_words if max_content_words is None else max_content_words
        )
        if not isinstance(query, str) or not query.strip() or len(query) > 500:
            return {
                "results": [],
                "error": "Context query must contain 1 to 500 characters.",
            }
        if type(count) is not int or not 1 <= count <= 100:
            return {
                "results": [],
                "error": "Context result count must be an integer from 1 to 100.",
            }
        if words is not None and (type(words) is not int or words <= 0):
            return {
                "results": [],
                "error": "Context content word limit must be a positive integer.",
            }
        if (
            not isinstance(self._api_key, str)
            or not self._api_key
            or any(not 33 <= ord(c) <= 126 for c in self._api_key)
        ):
            return {
                "results": [],
                "error": "Set a valid CONTEXT_DEV_API_KEY or api_key.",
            }
        if self._api_key.upper() in {
            "YOUR_CONTEXT_API_KEY",
            "YOUR_API_KEY",
        } or self._api_key.startswith("<"):
            return {
                "results": [],
                "error": "Replace the placeholder CONTEXT_DEV_API_KEY or api_key.",
            }

        try:
            with requests.post(
                "https://api.context.dev/v1/web/search",
                json={
                    "query": query,
                    "numResults": count,
                    "highlightsOptions": {"enabled": True},
                },
                headers={
                    "Authorization": "Bearer " + self._api_key,
                    "Content-Type": "application/json",
                },
                timeout=30,
                stream=True,
                allow_redirects=False,
            ) as response:
                status = response.status_code
                if status != 200:
                    if status in (401, 403):
                        message = (
                            "authentication failed; check your API key and permissions"
                        )
                    elif status == 402:
                        message = "credits exhausted; check your Context account"
                    elif status == 429:
                        message = "rate limit exceeded; try again later"
                    else:
                        message = "request failed"
                    return {
                        "results": [],
                        "error": f"Context search {message} (HTTP {status}).",
                    }
                body = bytearray()
                for chunk in response.iter_content(65536):
                    body.extend(chunk)
                    if len(body) > 2 * 1024 * 1024:
                        raise ValueError
                return self._parse_response(json.loads(body), count, words)
        except (requests.RequestException, ValueError, TypeError, RecursionError):
            return {
                "results": [],
                "error": "Context search failed, timed out or returned invalid data.",
            }

    def _parse_response(
        self, data: dict, count: int, words: int | None
    ) -> dict[str, Any]:
        """Validate a complete response before exposing citation content."""
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("results"), list)
            or data.get("partial", False) is not False
        ):
            raise ValueError
        results = []
        for row in data["results"]:
            if not isinstance(row, dict) or not isinstance(row.get("title"), str):
                raise TypeError
            url = row.get("url")
            if not isinstance(url, str) or any(
                c.isspace() or ord(c) < 32 or ord(c) == 127 or c == "\\" for c in url
            ):
                raise ValueError
            parsed = urlsplit(url)
            host = unquote(parsed.hostname or "")
            if (
                parsed.scheme not in ("https", "http")
                or not host
                or parsed.username is not None
                or parsed.password is not None
                or parsed.port == 0
            ):
                raise ValueError
            if any(
                c.isspace() or ord(c) < 32 or ord(c) == 127 or c in "/\\?#@"
                for c in host
            ):
                raise ValueError
            description = row.get("description")
            if description is not None and not isinstance(description, str):
                raise ValueError
            passages = []
            highlights = row.get("highlights")
            if highlights is not None:
                if not isinstance(highlights, dict) or not isinstance(
                    highlights.get("code"), str
                ):
                    raise ValueError
                if highlights["code"] == "SUCCESS":
                    passages = highlights.get("highlights")
                    if not isinstance(passages, list) or any(
                        not isinstance(p, str) for p in passages
                    ):
                        raise ValueError
                    passages = [p for p in passages if p.strip()]
            content = (
                "\n".join(passages)
                if passages
                else "Search description: " + (description or "")
            )
            results.append(
                {
                    "title": row["title"],
                    "url": url,
                    "content": self._truncate_content(content, words),
                }
            )
        return {"results": results[:count], "error": None}


class ContextSearchTool(Tool):
    """Callable Context search tool for normal toolkit consumers."""

    name: str = "context_search"
    description: str = "Search the web with Context.dev and return source URLs and query-relevant Highlights."
    inputs: dict[str, dict[str, str]] = {
        "query": {
            "type": "string",
            "description": "Search query (1 to 500 characters).",
        },
        "num_search_pages": {
            "type": "integer",
            "description": "Result count (1 to 100).",
        },
        "max_content_words": {
            "type": "integer",
            "description": "Positive content word limit per result.",
        },
    }
    required: list[str] | None = ["query"]
    search_context: SearchContext

    def __call__(
        self, query: str, num_search_pages: int = None, max_content_words: int = None
    ) -> dict[str, Any]:
        """Execute a search using configured defaults and optional limits."""
        return self.search_context.search(query, num_search_pages, max_content_words)


class ContextSearchToolkit(Toolkit):
    """Optional Context search toolkit; requests consume Context API credits."""

    def __init__(
        self,
        name: str = "ContextSearchToolkit",
        api_key: str | None = None,
        num_search_pages: int = 5,
        max_content_words: int | None = None,
    ):
        """Initialize a toolkit using a key or CONTEXT_DEV_API_KEY.

        Args:
            name: Toolkit name.
            api_key: API key; omitted from module serialization.
            num_search_pages: Default result count from 1 to 100.
            max_content_words: Optional positive word limit per result.
        """
        search = SearchContext(
            api_key=api_key,
            num_search_pages=num_search_pages,
            max_content_words=max_content_words,
        )
        super().__init__(name=name, tools=[ContextSearchTool(search_context=search)])
