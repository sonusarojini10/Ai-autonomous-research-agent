"""
graph/state.py
──────────────
Defines the shared state schema that flows through every node in the
LangGraph research pipeline.

LangGraph passes this dict between nodes; each node reads what it needs
and adds / updates fields before returning it.
"""

from __future__ import annotations

from typing import Any, Optional
from typing_extensions import TypedDict


class ResearchState(TypedDict, total=False):
    """
    Shared state for the AI Research Agent LangGraph workflow.

    Fields are organised by pipeline stage. All fields are optional
    (total=False) so nodes only need to populate what they produce.

    ── Input ────────────────────────────────────────────────────────
    query           Original user research query.

    ── Planner Agent output ─────────────────────────────────────────
    research_plan   Dict produced by the Planner (topic, concepts, queries, goals).
    main_topic      Concise topic label extracted from the plan.
    key_concepts    List[str] of key concepts.
    search_queries  List[str] of targeted search queries.

    ── Search Agent output ──────────────────────────────────────────
    raw_search_results  List[SearchResult] objects (title, url, content).

    ── Summarizer Agent output ──────────────────────────────────────
    source_summaries    List[dict] — one summary dict per source.

    ── Aggregator output ────────────────────────────────────────────
    aggregated_knowledge  Dict containing merged findings, technologies, gaps.

    ── Report Generator output ──────────────────────────────────────
    final_report    Markdown string of the complete research report.

    ── Pipeline metadata ────────────────────────────────────────────
    status          Current stage label (e.g. "planning_complete").
    logs            List[str] of timestamped log messages for debugging / UI.
    error           Optional error message if the pipeline was interrupted.
    """

    # ── Input
    query: str

    # ── Planner
    research_plan: dict[str, Any]
    main_topic: str
    key_concepts: list[str]
    search_queries: list[str]

    # ── Search
    raw_search_results: list[Any]           # List[SearchResult]

    # ── Summarizer
    source_summaries: list[dict[str, Any]]

    # ── Aggregator
    aggregated_knowledge: dict[str, Any]

    # ── Report
    final_report: str

    # ── Metadata
    status: str
    logs: list[str]
    error: Optional[str]


def initial_state(query: str) -> ResearchState:
    """Return a clean initial state for a new research job."""
    return ResearchState(
        query=query,
        research_plan={},
        main_topic="",
        key_concepts=[],
        search_queries=[],
        raw_search_results=[],
        source_summaries=[],
        aggregated_knowledge={},
        final_report="",
        status="started",
        logs=[f"[Pipeline] Research started for: '{query}'"],
        error=None,
    )
