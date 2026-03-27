from __future__ import annotations
import json
from langchain_core.messages import HumanMessage, SystemMessage
from graph.state import ResearchState
from utils.helpers import safe_json_parse, format_sources_for_display
from utils.prompts import AGGREGATOR_SYSTEM, AGGREGATOR_HUMAN, REPORT_SYSTEM, REPORT_HUMAN
from utils.retry import retry_with_backoff


def aggregate_knowledge(state: ResearchState, llm) -> ResearchState:
    summaries = state.get("source_summaries", [])
    topic = state.get("main_topic", state["query"])

    if not summaries:
        state["aggregated_knowledge"] = {
            "aggregated_findings": ["No findings — no sources were retrieved."],
            "all_technologies": [], "source_count": 0,
            "coverage_assessment": "No sources available.",
            "knowledge_gaps": ["All information"],
        }
        state["logs"].append("[Aggregator] No summaries to aggregate.")
        return state

    messages = [
        SystemMessage(content=AGGREGATOR_SYSTEM),
        HumanMessage(content=AGGREGATOR_HUMAN.format(
            topic=topic, summaries=json.dumps(summaries, indent=2)
        )),
    ]
    response = retry_with_backoff(lambda: llm.invoke(messages))
    parsed = safe_json_parse(response.content)

    state["aggregated_knowledge"] = parsed
    state["status"] = "aggregation_complete"
    state["logs"].append(
        f"[Aggregator] Combined {len(summaries)} summaries. "
        f"Found {len(parsed.get('all_technologies', []))} technologies."
    )
    return state


def generate_report(state: ResearchState, llm) -> ResearchState:
    topic = state.get("main_topic", state["query"])
    plan = json.dumps(state.get("research_plan", {}), indent=2)
    knowledge = json.dumps(state.get("aggregated_knowledge", {}), indent=2)
    summaries = format_sources_for_display(state.get("source_summaries", []))

    messages = [
        SystemMessage(content=REPORT_SYSTEM),
        HumanMessage(content=REPORT_HUMAN.format(
            topic=topic, plan=plan, knowledge=knowledge, summaries=summaries,
        )),
    ]
    response = retry_with_backoff(lambda: llm.invoke(messages))
    state["final_report"] = response.content
    state["status"] = "report_complete"
    state["logs"].append("[ReportGenerator] Final report generated successfully.")
    return state