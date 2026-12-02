import os
import requests
from typing import Dict, Any, Optional, List
from pydantic import Field
from .search_base import SearchBase
from .tool import Tool, Toolkit
from evoagentx.core.logging import logger
import dotenv

dotenv.load_dotenv()


class SearchFirecrawl(SearchBase):
    """
    Firecrawl search tool that searches the web and news through the Firecrawl
    /v2/search API, with optional full-page markdown for each result.
    """

    api_key: Optional[str] = Field(default=None, description="Firecrawl API authentication key")
    sources: Optional[List[str]] = Field(default=None, description="Result sources to search: 'web' and/or 'news'")
    scrape_content: Optional[bool] = Field(default=False, description="Return the full page markdown for each result")
    timeout: Optional[int] = Field(default=60, description="Request timeout in seconds")

    def __init__(
        self,
        name: str = "SearchFirecrawl",
        num_search_pages: Optional[int] = 5,
        max_content_words: Optional[int] = None,
        api_key: Optional[str] = None,
        sources: Optional[List[str]] = None,
        scrape_content: Optional[bool] = False,
        timeout: Optional[int] = 60,
        **kwargs
    ):
        """
        Initialize the Firecrawl Search tool.

        Args:
            name (str): Name of the tool
            num_search_pages (int): Number of search results to retrieve
            max_content_words (int): Maximum number of words to include in content
            api_key (str): Firecrawl API authentication key (can also use FIRECRAWL_API_KEY env var)
            sources (List[str]): Result sources to search, 'web' and/or 'news'. Default: ['web']
            scrape_content (bool): Whether to return the full page markdown for each result
            timeout (int): Request timeout in seconds
            **kwargs: Additional keyword arguments for parent class initialization
        """
        super().__init__(
            name=name,
            num_search_pages=num_search_pages,
            max_content_words=max_content_words,
            api_key=api_key,
            sources=sources or ["web"],
            scrape_content=scrape_content,
            timeout=timeout,
            **kwargs
        )

        self.api_key = api_key or os.getenv("FIRECRAWL_API_KEY", "")
        self.api_url = os.getenv("FIRECRAWL_API_URL", "https://api.firecrawl.dev").rstrip("/")

        if not self.api_key:
            logger.warning("Firecrawl API key not found. Set FIRECRAWL_API_KEY environment variable or pass api_key parameter.")

    def _build_payload(
        self,
        query: str,
        num_results: int,
        sources: List[str],
        scrape_content: bool,
        location: str = None,
        tbs: str = None,
    ) -> Dict[str, Any]:
        """
        Build the request body for the Firecrawl /v2/search endpoint.

        Args:
            query (str): Search query
            num_results (int): Number of results to retrieve
            sources (List[str]): Result sources to search
            scrape_content (bool): Whether to request page markdown
            location (str): Geographic location for localized results
            tbs (str): Time-based filter (e.g. 'qdr:d', 'qdr:w', 'qdr:m', 'qdr:y')

        Returns:
            Dict[str, Any]: Request body
        """
        payload = {
            "query": query,
            "limit": num_results,
            "sources": sources,
            "origin": "evoagentx",
        }
        if scrape_content:
            payload["scrapeOptions"] = {"formats": ["markdown"], "onlyMainContent": True}
        if location:
            payload["location"] = location
        if tbs:
            payload["tbs"] = tbs
        return payload

    def _process_firecrawl_results(self, data: Dict[str, Any], max_content_words: int = None) -> Dict[str, Any]:
        """
        Process the Firecrawl search response into the standard result format.

        Args:
            data (Dict[str, Any]): The 'data' object of the Firecrawl response
            max_content_words (int): Maximum words per result content

        Returns:
            Dict[str, Any]: Structured response with processed results
        """
        processed_results = []

        for result in data.get("web") or []:
            content = result.get("markdown") or result.get("description") or ""
            if content and max_content_words:
                content = self._truncate_content(content, max_content_words)
            processed_results.append({
                "title": result.get("title") or "No Title",
                "content": content,
                "url": result.get("url", ""),
                "type": "web",
            })

        for result in data.get("news") or []:
            content = result.get("markdown") or result.get("snippet") or ""
            if content and max_content_words:
                content = self._truncate_content(content, max_content_words)
            entry = {
                "title": result.get("title") or "No Title",
                "content": content,
                "url": result.get("url", ""),
                "type": "news",
            }
            if result.get("date"):
                entry["date"] = result["date"]
            processed_results.append(entry)

        return {"results": processed_results, "error": None}

    def _handle_api_errors(self, error: Exception) -> str:
        """
        Handle Firecrawl API specific errors with appropriate messages.

        Args:
            error (Exception): The exception that occurred

        Returns:
            str: User-friendly error message
        """
        if isinstance(error, requests.Timeout):
            return "Firecrawl API request timeout. Please try again."

        response = getattr(error, "response", None)
        if response is None:
            return f"Firecrawl API error: {str(error)}"

        status_code = response.status_code
        if status_code == 401:
            return "Invalid or missing Firecrawl API key. Please set FIRECRAWL_API_KEY environment variable."
        if status_code == 402:
            return "Firecrawl account has insufficient credits for this request."
        if status_code == 429:
            return "Firecrawl API rate limit exceeded. Please try again later."

        try:
            body = response.json()
            detail = body.get("error") or ""
            if body.get("details"):
                detail = f"{detail} {body['details']}".strip()
        except ValueError:
            detail = response.text
        return f"Firecrawl API error ({status_code}): {detail or str(error)}"

    def search(
        self,
        query: str,
        num_search_pages: int = None,
        max_content_words: int = None,
        sources: List[str] = None,
        scrape_content: bool = None,
        location: str = None,
        tbs: str = None,
    ) -> Dict[str, Any]:
        """
        Search the web using the Firecrawl API.

        Args:
            query (str): The search query
            num_search_pages (int): Number of search results to retrieve
            max_content_words (int): Maximum number of words to include in content
            sources (List[str]): Result sources to search, 'web' and/or 'news'
            scrape_content (bool): Whether to return the full page markdown for each result
            location (str): Geographic location for localized results (e.g., 'Germany')
            tbs (str): Time-based filter (e.g., 'qdr:d' past day, 'qdr:w' past week)

        Returns:
            Dict[str, Any]: Contains search results and optional error message
        """
        num_search_pages = num_search_pages or self.num_search_pages
        max_content_words = max_content_words or self.max_content_words
        sources = sources or self.sources
        scrape_content = self.scrape_content if scrape_content is None else scrape_content

        if not query or not query.strip():
            return {"results": [], "error": "Search query must not be empty."}

        unsupported = [source for source in sources if source not in ("web", "news")]
        if unsupported:
            return {"results": [], "error": f"Unsupported sources: {unsupported}. Use 'web' and/or 'news'."}

        if not self.api_key:
            error_msg = (
                "Firecrawl API key is required. Please set FIRECRAWL_API_KEY environment variable "
                "or pass api_key parameter. Get your key from: "
                "https://www.firecrawl.dev/app/api-keys?utm_source=evoagentx&utm_medium=integration"
            )
            logger.error(error_msg)
            return {"results": [], "error": error_msg}

        try:
            logger.info(
                f"Searching Firecrawl: {query}, sources={sources}, "
                f"num_results={num_search_pages}, scrape_content={scrape_content}"
            )

            payload = self._build_payload(
                query=query,
                num_results=num_search_pages,
                sources=sources,
                scrape_content=scrape_content,
                location=location,
                tbs=tbs,
            )
            response = requests.post(
                f"{self.api_url}/v2/search",
                json=payload,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=self.timeout,
            )
            response.raise_for_status()
            body = response.json()

            if not body.get("success", False):
                raise RuntimeError(body.get("error") or "Search request was not successful")

            result = self._process_firecrawl_results(body.get("data") or {}, max_content_words)

            logger.info(f"Successfully retrieved {len(result['results'])} results from Firecrawl")
            return result

        except Exception as e:
            error_msg = self._handle_api_errors(e)
            logger.error(f"Firecrawl search failed: {error_msg}")
            return {"results": [], "error": error_msg}


class FirecrawlSearchTool(Tool):
    name: str = "firecrawl_search"
    description: str = (
        "Search the web and news using Firecrawl. "
        "Returns titles, URLs and snippets, with optional full-page markdown for each result."
    )
    inputs: Dict[str, Dict[str, str]] = {
        "query": {
            "type": "string",
            "description": "The search query to execute"
        },
        "num_search_pages": {
            "type": "integer",
            "description": "Number of search results to retrieve per source (1-100). Default: 5"
        },
        "max_content_words": {
            "type": "integer",
            "description": "Maximum number of words to include in content per result. None means no limit. Default: None"
        },
        "sources": {
            "type": "string",
            "description": "Comma-separated result sources: 'web', 'news' or 'web,news'. Default: 'web'"
        },
        "scrape_content": {
            "type": "boolean",
            "description": "Return the full page markdown for each result instead of the snippet. Default: False"
        },
        "location": {
            "type": "string",
            "description": "Geographic location for localized results (e.g., 'Germany', 'San Francisco,California,United States')"
        },
        "tbs": {
            "type": "string",
            "description": "Time-based filter: 'qdr:h' (past hour), 'qdr:d' (past day), 'qdr:w' (past week), 'qdr:m' (past month), 'qdr:y' (past year)"
        }
    }
    required: Optional[List[str]] = ["query"]

    def __init__(self, search_firecrawl: SearchFirecrawl = None):
        super().__init__()
        self.search_firecrawl = search_firecrawl

    def __call__(
        self,
        query: str,
        num_search_pages: int = None,
        max_content_words: int = None,
        sources: str = None,
        scrape_content: bool = None,
        location: str = None,
        tbs: str = None,
    ) -> Dict[str, Any]:
        """Execute Firecrawl search using the SearchFirecrawl instance."""
        if not self.search_firecrawl:
            raise RuntimeError("Firecrawl search instance not initialized")

        try:
            source_list = [s.strip() for s in sources.split(",") if s.strip()] if sources else None

            return self.search_firecrawl.search(
                query=query,
                num_search_pages=num_search_pages,
                max_content_words=max_content_words,
                sources=source_list,
                scrape_content=scrape_content,
                location=location,
                tbs=tbs,
            )
        except Exception as e:
            return {"results": [], "error": f"Error executing Firecrawl search: {str(e)}"}


class FirecrawlSearchToolkit(Toolkit):
    def __init__(
        self,
        name: str = "FirecrawlSearchToolkit",
        api_key: Optional[str] = None,
        num_search_pages: Optional[int] = 5,
        max_content_words: Optional[int] = None,
        sources: Optional[List[str]] = None,
        scrape_content: Optional[bool] = False,
        timeout: Optional[int] = 60,
        **kwargs
    ):
        """
        Initialize Firecrawl Search Toolkit.

        Args:
            name (str): Name of the toolkit
            api_key (str): Firecrawl API authentication key
            num_search_pages (int): Default number of search results to retrieve
            max_content_words (int): Default maximum words per result content
            sources (List[str]): Default result sources, 'web' and/or 'news'
            scrape_content (bool): Whether to return full page markdown for results by default
            timeout (int): Request timeout in seconds
            **kwargs: Additional keyword arguments
        """
        search_firecrawl = SearchFirecrawl(
            name="SearchFirecrawl",
            api_key=api_key,
            num_search_pages=num_search_pages,
            max_content_words=max_content_words,
            sources=sources,
            scrape_content=scrape_content,
            timeout=timeout,
            **kwargs
        )

        tools = [
            FirecrawlSearchTool(search_firecrawl=search_firecrawl)
        ]

        super().__init__(name=name, tools=tools)

        self.search_firecrawl = search_firecrawl
