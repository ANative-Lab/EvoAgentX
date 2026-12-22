import os
from typing import Any, Dict, List, Optional
import dotenv
import requests
from pydantic import Field

from .search_base import SearchBase
from .tool import Tool, Toolkit
from evoagentx.core.logging import logger

dotenv.load_dotenv()

KEENABLE_SEARCH_URL = "https://api.keenable.ai/v1/search"


class SearchKeenable(SearchBase):
    """
    Keenable search tool providing semantic web search via the Keenable Search API.
    Supports 'pro' and 'realtime' modes, site/domain-exclusion filters, and date filters.
    """

    api_key: Optional[str] = Field(default=None, description="Keenable API authentication key")
    mode: Optional[str] = Field(default="pro", description="Search mode: 'pro' (default) or 'realtime'")
    base_url: str = Field(default=KEENABLE_SEARCH_URL, description="Keenable Search API endpoint")

    def __init__(
        self,
        name: str = "SearchKeenable",
        num_search_pages: Optional[int] = 10,
        max_content_words: Optional[int] = None,
        api_key: Optional[str] = None,
        mode: Optional[str] = "pro",
        base_url: str = KEENABLE_SEARCH_URL,
        **kwargs,
    ):
        super().__init__(
            name=name,
            num_search_pages=num_search_pages,
            max_content_words=max_content_words,
            api_key=api_key,
            mode=mode,
            base_url=base_url,
            **kwargs,
        )
        self.api_key = api_key or os.getenv("KEENABLE_API_KEY", "")
        self.mode = mode or "pro"
        self.base_url = base_url or KEENABLE_SEARCH_URL

        if not self.api_key:
            logger.warning(
                "Keenable API key not found. Set KEENABLE_API_KEY environment variable or pass api_key parameter."
            )

    def _process_results(
        self,
        data: Dict[str, Any],
        max_content_words: Optional[int] = None,
    ) -> Dict[str, Any]:
        items = data.get("results") or []
        processed: List[Dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            snippet = str(item.get("snippet") or "")
            if max_content_words is not None and snippet:
                words = snippet.split()
                if len(words) > max_content_words:
                    snippet = " ".join(words[:max_content_words]) + "..."
            entry: Dict[str, Any] = {
                "title": str(item.get("title") or "No Title"),
                "url": str(item.get("url") or ""),
                "snippet": snippet,
                "content": snippet,
            }
            if item.get("published_at"):
                entry["published_at"] = item["published_at"]
            if item.get("acquired_at"):
                entry["acquired_at"] = item["acquired_at"]
            processed.append(entry)
        return {"results": processed, "error": None}

    def search(
        self,
        query: str,
        num_search_pages: Optional[int] = None,
        max_content_words: Optional[int] = None,
        mode: Optional[str] = None,
        site: Optional[str] = None,
        exclude_domains: Optional[List[str]] = None,
        published_after: Optional[str] = None,
        published_before: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Search the web using the Keenable Search API."""
        num_search_pages = num_search_pages or self.num_search_pages or 10
        max_content_words = max_content_words if max_content_words is not None else self.max_content_words
        effective_mode = mode or self.mode or "pro"

        if not self.api_key:
            return {
                "results": [],
                "error": "Keenable API key is required. Set KEENABLE_API_KEY or pass api_key.",
            }
        if not query or not query.strip():
            return {"results": [], "error": "Search query must not be empty."}

        payload: Dict[str, Any] = {
            "query": query,
            "max_results": int(num_search_pages),
            "mode": effective_mode,
        }
        if site:
            payload["site"] = site
        if exclude_domains:
            payload["exclude_domains"] = exclude_domains
        if published_after:
            payload["published_after"] = published_after
        if published_before:
            payload["published_before"] = published_before

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        try:
            resp = requests.post(self.base_url, json=payload, headers=headers, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            return self._process_results(data, max_content_words=max_content_words)
        except requests.HTTPError as e:
            status = e.response.status_code if e.response is not None else "unknown"
            return {"results": [], "error": f"Keenable API HTTP error ({status}): {e}"}
        except Exception as e:
            return {"results": [], "error": f"Keenable API error: {e}"}


class KeenableSearchTool(Tool):
    name: str = "keenable_search"
    description: str = (
        "Search the web using Keenable's semantic search API. Returns ranked results with title, URL, and markdown snippet."
    )
    inputs: Dict[str, Dict[str, str]] = {
        "query": {
            "type": "string",
            "description": "The search query in plain language (supports quoted phrases, site:, and - exclusions).",
        },
        "num_search_pages": {
            "type": "integer",
            "description": "Number of search results to retrieve. Default: 10",
        },
        "max_content_words": {
            "type": "integer",
            "description": "Maximum number of words per result snippet. Default: None",
        },
        "mode": {
            "type": "string",
            "description": "Search mode: 'pro' (default) or 'realtime'",
        },
        "site": {
            "type": "string",
            "description": "Optional single site filter (e.g., 'python.org').",
        },
        "exclude_domains": {
            "type": "string",
            "description": "Optional comma-separated list of hostnames to exclude.",
        },
        "published_after": {
            "type": "string",
            "description": "Optional ISO 8601 date/timestamp or relative delta (e.g., '7d').",
        },
        "published_before": {
            "type": "string",
            "description": "Optional ISO 8601 date/timestamp upper bound.",
        },
    }
    required: Optional[List[str]] = ["query"]

    def __init__(self, search_keenable: Optional[SearchKeenable] = None):
        super().__init__()
        self.search_keenable = search_keenable

    def __call__(
        self,
        query: str,
        num_search_pages: int = None,
        max_content_words: int = None,
        mode: str = None,
        site: str = None,
        exclude_domains: str = None,
        published_after: str = None,
        published_before: str = None,
    ) -> Dict[str, Any]:
        if not self.search_keenable:
            raise RuntimeError("Keenable search instance not initialized")

        exclude_list = (
            [d.strip() for d in exclude_domains.split(",") if d.strip()]
            if exclude_domains
            else None
        )
        return self.search_keenable.search(
            query=query,
            num_search_pages=num_search_pages,
            max_content_words=max_content_words,
            mode=mode,
            site=site,
            exclude_domains=exclude_list,
            published_after=published_after,
            published_before=published_before,
        )


class KeenableSearchToolkit(Toolkit):
    def __init__(
        self,
        name: str = "KeenableSearchToolkit",
        api_key: Optional[str] = None,
        num_search_pages: Optional[int] = 10,
        max_content_words: Optional[int] = None,
        mode: Optional[str] = "pro",
        **kwargs,
    ):
        search_keenable = SearchKeenable(
            name="SearchKeenable",
            api_key=api_key,
            num_search_pages=num_search_pages,
            max_content_words=max_content_words,
            mode=mode,
            **kwargs,
        )
        tools = [KeenableSearchTool(search_keenable=search_keenable)]
        super().__init__(name=name, tools=tools)
        self.search_keenable = search_keenable
