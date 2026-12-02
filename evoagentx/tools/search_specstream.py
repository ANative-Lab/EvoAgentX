import os
import requests
from typing import Dict, Any, Optional, List
from pydantic import Field
from .search_base import SearchBase
from .tool import Tool, Toolkit
from evoagentx.core.logging import logger
import dotenv

dotenv.load_dotenv()


class SearchSpecStream(SearchBase):
    """
    SpecStream web search tool. Calls the SpecStream Search API and returns
    ranked results with the best passages read from each page.
    """

    api_key: Optional[str] = Field(default=None, description="SpecStream API key")
    base_url: Optional[str] = Field(default="https://api.specstream.ai", description="SpecStream API base URL")
    speed: Optional[str] = Field(default="fast", description="Search speed: 'fast' or 'default'")
    passages: Optional[bool] = Field(default=True, description="Read each page and return its best passages")

    def __init__(
        self,
        name: str = "SearchSpecStream",
        num_search_pages: Optional[int] = 10,
        max_content_words: Optional[int] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        speed: Optional[str] = "fast",
        passages: Optional[bool] = True,
        **kwargs
    ):
        """
        Initialize the SpecStream Search tool.

        Args:
            name (str): Name of the tool
            num_search_pages (int): Number of search results to retrieve
            max_content_words (int): Maximum number of words to include in content
            api_key (str): SpecStream API key (can also use SPECSTREAM_API_KEY env var)
            base_url (str): API base URL (can also use SPECSTREAM_API_URL env var)
            speed (str): 'fast' (default) or 'default'
            passages (bool): Return the best passages read from each page
            **kwargs: Additional keyword arguments for parent class initialization
        """
        super().__init__(
            name=name,
            num_search_pages=num_search_pages,
            max_content_words=max_content_words,
            api_key=api_key,
            speed=speed,
            passages=passages,
            **kwargs
        )

        self.api_key = api_key or os.getenv("SPECSTREAM_API_KEY", "")
        self.base_url = (base_url or os.getenv("SPECSTREAM_API_URL") or "https://api.specstream.ai").rstrip("/")
        self.speed = speed
        self.passages = passages

        if not self.api_key:
            logger.warning("SpecStream API key not found. Set SPECSTREAM_API_KEY environment variable or pass api_key parameter.")

    def _process_specstream_results(self, data: Dict[str, Any], max_content_words: int = None) -> Dict[str, Any]:
        """
        Map a SpecStream response to the standard result format.

        Args:
            data (Dict[str, Any]): JSON body of the SpecStream response ({"data": {...}})
            max_content_words (int): Maximum words per result content

        Returns:
            Dict[str, Any]: Structured response with processed results
        """
        data = data.get("data") if isinstance(data, dict) else None
        data = data if isinstance(data, dict) else {}

        page_passages: Dict[str, List[str]] = {}
        for passage in data.get("passages") or []:
            if isinstance(passage, dict) and passage.get("url") and passage.get("text"):
                page_passages.setdefault(str(passage["url"]), []).append(str(passage["text"]))

        processed_results = []
        for source in data.get("sources") or []:
            if not isinstance(source, dict) or not source.get("url"):
                continue
            url = str(source["url"])
            highlights = source.get("highlights") or page_passages.get(url) or []
            if isinstance(highlights, str):
                highlights = [highlights]
            content = "\n".join(str(h) for h in highlights if h) or str(source.get("snippet") or "")

            if content and max_content_words:
                content = self._truncate_content(content, max_content_words)

            entry = {
                "title": source.get("title") or "No Title",
                "content": content,
                "url": url,
            }
            published = source.get("published") or source.get("published_at")
            if published:
                entry["published_date"] = published

            processed_results.append(entry)

        return {
            "results": processed_results,
            "error": None
        }

    def search(
        self,
        query: str,
        num_search_pages: int = None,
        max_content_words: int = None,
        speed: str = None,
    ) -> Dict[str, Any]:
        """
        Search the web with the SpecStream Search API.

        Args:
            query (str): The search query
            num_search_pages (int): Number of search results to retrieve
            max_content_words (int): Maximum number of words to include in content
            speed (str): 'fast' or 'default'

        Returns:
            Dict[str, Any]: Contains search results and optional error message
        """
        num_search_pages = num_search_pages or self.num_search_pages
        max_content_words = max_content_words or self.max_content_words
        speed = speed or self.speed

        if not self.api_key:
            error_msg = (
                "SpecStream API key is required. Please set SPECSTREAM_API_KEY environment variable "
                "or pass api_key parameter. Get your key from: https://specstream.ai"
            )
            logger.error(error_msg)
            return {"results": [], "error": error_msg}

        params = {"q": query, "num": num_search_pages, "speed": speed}
        if self.passages:
            params["passages"] = "true"

        try:
            logger.info(f"Searching SpecStream: {query}, num={num_search_pages}, speed={speed}")
            response = requests.get(
                f"{self.base_url}/v1/web-search",
                headers={"Authorization": f"Bearer {self.api_key}"},
                params=params,
                timeout=30,
            )
            if response.status_code == 401:
                return {"results": [], "error": "Invalid or missing SpecStream API key. Please set SPECSTREAM_API_KEY environment variable."}
            if response.status_code == 429:
                return {"results": [], "error": "SpecStream API rate limit exceeded. Please try again later."}
            response.raise_for_status()

            result = self._process_specstream_results(response.json(), max_content_words)
            logger.info(f"Successfully retrieved {len(result['results'])} results from SpecStream")
            return result

        except requests.exceptions.RequestException as e:
            error_msg = f"SpecStream API error: {str(e)}"
            logger.error(f"SpecStream search failed: {error_msg}")
            return {"results": [], "error": error_msg}
        except ValueError as e:
            error_msg = f"SpecStream API returned invalid JSON: {str(e)}"
            logger.error(error_msg)
            return {"results": [], "error": error_msg}


class SpecStreamSearchTool(Tool):
    name: str = "specstream_search"
    description: str = (
        "Search the live web with SpecStream. Returns ranked results with "
        "title, URL and the most relevant passages read from each page."
    )
    inputs: Dict[str, Dict[str, str]] = {
        "query": {
            "type": "string",
            "description": "The search query to execute"
        },
        "num_search_pages": {
            "type": "integer",
            "description": "Number of search results to retrieve. Default: 10"
        },
        "max_content_words": {
            "type": "integer",
            "description": "Maximum number of words to include in content per result. None means no limit. Default: None"
        },
        "speed": {
            "type": "string",
            "description": "Search speed: 'fast' (default) or 'default'"
        }
    }
    required: Optional[List[str]] = ["query"]

    def __init__(self, search_specstream: SearchSpecStream = None):
        super().__init__()
        self.search_specstream = search_specstream

    def __call__(
        self,
        query: str,
        num_search_pages: int = None,
        max_content_words: int = None,
        speed: str = None,
    ) -> Dict[str, Any]:
        """Execute SpecStream search using the SearchSpecStream instance."""
        if not self.search_specstream:
            raise RuntimeError("SpecStream search instance not initialized")

        try:
            return self.search_specstream.search(
                query=query,
                num_search_pages=num_search_pages,
                max_content_words=max_content_words,
                speed=speed,
            )
        except Exception as e:
            return {"results": [], "error": f"Error executing SpecStream search: {str(e)}"}


class SpecStreamSearchToolkit(Toolkit):
    def __init__(
        self,
        name: str = "SpecStreamSearchToolkit",
        api_key: Optional[str] = None,
        num_search_pages: Optional[int] = 10,
        max_content_words: Optional[int] = None,
        speed: Optional[str] = "fast",
        passages: Optional[bool] = True,
        **kwargs
    ):
        """
        Initialize SpecStream Search Toolkit.

        Args:
            name (str): Name of the toolkit
            api_key (str): SpecStream API key
            num_search_pages (int): Default number of search results to retrieve
            max_content_words (int): Default maximum words per result content
            speed (str): Default search speed - 'fast' or 'default'
            passages (bool): Return the best passages read from each page
            **kwargs: Additional keyword arguments
        """
        search_specstream = SearchSpecStream(
            name="SearchSpecStream",
            api_key=api_key,
            num_search_pages=num_search_pages,
            max_content_words=max_content_words,
            speed=speed,
            passages=passages,
            **kwargs
        )

        tools = [
            SpecStreamSearchTool(search_specstream=search_specstream)
        ]

        super().__init__(name=name, tools=tools)

        self.search_specstream = search_specstream
