"""
agents/search_agent.py
──────────────────────
Search Agent — Step 2 of the LangGraph pipeline.

Responsibility:
  Execute every search query produced by the Planner Agent, retrieve
  web pages, and store raw search results in the shared state for the
  Summarizer Agent to process.

Input state keys:  search_queries, main_topic
Output state keys: raw_search_results
"""

from __future__ import annotations

from tools.web_search import web_search, SearchResult
from graph.state import ResearchState


def search_agent(state: ResearchState) -> ResearchState:
    """
    Run all planned search queries and aggregate raw results.

    Deduplication is performed by URL so the same page is never
    processed twice, even if multiple queries return it.

    Args:
        state: Current pipeline state (must contain 'search_queries').

    Returns:
        Updated state with 'raw_search_results' populated.
    """
    queries: list[str] = state.get("search_queries", [])
    seen_urls: set[str] = set()
    all_results: list[SearchResult] = []

    for query in queries:
        state["logs"].append(f"[Search] Querying: '{query}'")

        try:
            response = web_search(query, fetch_content=True)
            backend = response.backend_used

            for result in response.results:
                # Deduplicate by URL
                if result.url and result.url not in seen_urls:
                    seen_urls.add(result.url)
                    all_results.append(result)

            state["logs"].append(
                f"[Search] '{query}' → {len(response.results)} results via {backend}"
            )

        except Exception as e:
            state["logs"].append(f"[Search] ERROR on query '{query}': {e}")

    state["raw_search_results"] = all_results
    state["status"] = "search_complete"
    state["logs"].append(
        f"[Search] Total unique sources collected: {len(all_results)}"
    )

    return state
