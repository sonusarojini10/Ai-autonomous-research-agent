"""
tools/web_search.py
───────────────────
Web search + page-content extraction tools used by the Search Agent.

Supports two search backends (auto-selected based on available API keys):
  1. Tavily  — higher quality, requires TAVILY_API_KEY
  2. DuckDuckGo — free, no key needed (rate-limited on heavy use)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import requests
from bs4 import BeautifulSoup

from utils.helpers import get_env, truncate


# ── Data Models ───────────────────────────────────────────────────────────────

@dataclass
class SearchResult:
    """Represents a single search result with its content."""
    title: str
    url: str
    snippet: str
    content: str = ""          # Full page text (populated by fetch_page_content)
    fetch_error: Optional[str] = None


@dataclass
class SearchResponse:
    """Aggregated response from a search query."""
    query: str
    results: list[SearchResult] = field(default_factory=list)
    backend_used: str = "unknown"


# ── Page Content Extractor ────────────────────────────────────────────────────

def fetch_page_content(url: str, max_chars: int | None = None) -> tuple[str, str | None]:
    """
    Fetch and clean the main text content from a URL.

    Returns:
        (content, error_message) — error_message is None on success.
    """
    if max_chars is None:
        max_chars = int(get_env("MAX_PAGE_CHARS", "3000"))

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (compatible; ResearchAgent/1.0; "
            "+https://github.com/your-org/ai-research-agent)"
        )
    }

    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "lxml")

        # Remove noise elements
        for tag in soup(["script", "style", "nav", "footer", "header",
                          "aside", "form", "noscript", "iframe"]):
            tag.decompose()

        # Prefer <article> or <main> blocks; fall back to <body>
        main = soup.find("article") or soup.find("main") or soup.body
        raw_text = main.get_text(separator=" ", strip=True) if main else ""

        # Collapse whitespace
        import re
        cleaned = re.sub(r"\s+", " ", raw_text).strip()
        return truncate(cleaned, max_chars), None

    except requests.exceptions.Timeout:
        return "", "Request timed out"
    except requests.exceptions.HTTPError as e:
        return "", f"HTTP {e.response.status_code}"
    except Exception as e:
        return "", str(e)


# ── Tavily Search Backend ─────────────────────────────────────────────────────

def _search_tavily(query: str, max_results: int) -> SearchResponse:
    """Search using the Tavily API."""
    try:
        from langchain_community.tools.tavily_search import TavilySearchResults
        tool = TavilySearchResults(max_results=max_results)
        raw = tool.invoke({"query": query})

        results = []
        for item in raw:
            results.append(SearchResult(
                title=item.get("title", ""),
                url=item.get("url", ""),
                snippet=item.get("content", "")[:500],
                content=item.get("content", ""),
            ))
        return SearchResponse(query=query, results=results, backend_used="tavily")

    except Exception as e:
        # Fall back to DuckDuckGo silently
        print(f"[WebSearch] Tavily failed ({e}), falling back to DuckDuckGo.")
        return _search_duckduckgo(query, max_results)


# ── DuckDuckGo Search Backend ─────────────────────────────────────────────────

def _search_duckduckgo(query: str, max_results: int) -> SearchResponse:
    """Search using DuckDuckGo (no API key required)."""
    from duckduckgo_search import DDGS

    results = []
    with DDGS() as ddgs:
        for item in ddgs.text(query, max_results=max_results):
            results.append(SearchResult(
                title=item.get("title", ""),
                url=item.get("href", ""),
                snippet=item.get("body", "")[:500],
            ))

    return SearchResponse(query=query, results=results, backend_used="duckduckgo")


# ── Public Interface ──────────────────────────────────────────────────────────

def web_search(query: str, max_results: int | None = None, fetch_content: bool = True) -> SearchResponse:
    """
    Execute a web search and optionally fetch full page content.

    Args:
        query:         The search query string.
        max_results:   Number of results to return (default: SEARCH_MAX_RESULTS env var).
        fetch_content: If True, attempt to fetch full page text for each result.

    Returns:
        SearchResponse with populated results.
    """
    if max_results is None:
        max_results = int(get_env("SEARCH_MAX_RESULTS", "5"))

    # Choose backend
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    if tavily_key:
        response = _search_tavily(query, max_results)
    else:
        response = _search_duckduckgo(query, max_results)

    # Optionally fetch full page content
    if fetch_content:
        for result in response.results:
            if result.url and not result.content:
                content, error = fetch_page_content(result.url)
                result.content = content or result.snippet
                result.fetch_error = error

    return response
