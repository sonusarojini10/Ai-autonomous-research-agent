"""
graph/research_graph.py
───────────────────────
Defines and compiles the LangGraph stateful workflow for the AI Research Agent.

Workflow
────────
  START
    │
    ▼
  [planner_node]   ← Planner Agent: build research plan
    │
    ▼
  [search_node]    ← Search Agent: retrieve web sources
    │
    ▼
  [summarizer_node] ← Summarizer Agent: extract insights per source
    │
    ▼
  [aggregator_node] ← Knowledge Aggregator: merge all findings
    │
    ▼
  [report_node]    ← Report Generator: produce final markdown report
    │
    ▼
  END

Each node receives and returns the full ResearchState dict.
The LLM is injected via functools.partial so the graph is testable
with any LangChain-compatible model.
"""

from __future__ import annotations

import functools

from langgraph.graph import StateGraph, END

from graph.state import ResearchState
from agents.planner_agent import planner_agent
from agents.search_agent import search_agent
from agents.summarizer_agent import summarizer_agent
from agents.report_agent import aggregate_knowledge, generate_report


# ── Node wrappers ─────────────────────────────────────────────────────────────
# LangGraph nodes must accept only (state) → state.
# We use functools.partial to bind the LLM at graph-build time.

def _make_planner_node(llm):
    def node(state: ResearchState) -> ResearchState:
        return planner_agent(state, llm)
    return node


def _make_summarizer_node(llm):
    def node(state: ResearchState) -> ResearchState:
        return summarizer_agent(state, llm)
    return node


def _make_aggregator_node(llm):
    def node(state: ResearchState) -> ResearchState:
        return aggregate_knowledge(state, llm)
    return node


def _make_report_node(llm):
    def node(state: ResearchState) -> ResearchState:
        return generate_report(state, llm)
    return node


# ── Graph Builder ─────────────────────────────────────────────────────────────

def build_research_graph(llm):
    """
    Assemble and compile the LangGraph research workflow.

    Args:
        llm: Any LangChain-compatible LLM (e.g. ChatOpenAI).

    Returns:
        A compiled LangGraph `CompiledGraph` ready to invoke.
    """
    graph = StateGraph(ResearchState)

    # ── Register nodes
    graph.add_node("planner",    _make_planner_node(llm))
    graph.add_node("search",     search_agent)           # no LLM needed
    graph.add_node("summarizer", _make_summarizer_node(llm))
    graph.add_node("aggregator", _make_aggregator_node(llm))
    graph.add_node("reporter",   _make_report_node(llm))

    # ── Define edges (linear pipeline)
    graph.set_entry_point("planner")
    graph.add_edge("planner",    "search")
    graph.add_edge("search",     "summarizer")
    graph.add_edge("summarizer", "aggregator")
    graph.add_edge("aggregator", "reporter")
    graph.add_edge("reporter",   END)

    return graph.compile()


# ── Convenience runner ────────────────────────────────────────────────────────

def run_research_pipeline(query: str, llm) -> ResearchState:
    """
    Run the full research pipeline for a given query.

    Args:
        query: User's natural-language research question.
        llm:   Configured LangChain LLM.

    Returns:
        Final ResearchState after all nodes have executed.
    """
    from graph.state import initial_state

    compiled_graph = build_research_graph(llm)
    state = initial_state(query)
    result = compiled_graph.invoke(state)
    return result
