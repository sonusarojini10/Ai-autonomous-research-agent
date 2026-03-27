from __future__ import annotations
from langchain_core.messages import HumanMessage, SystemMessage
from graph.state import ResearchState
from utils.helpers import safe_json_parse
from utils.prompts import PLANNER_SYSTEM, PLANNER_HUMAN
from utils.retry import retry_with_backoff


def planner_agent(state: ResearchState, llm) -> ResearchState:
    query = state["query"]
    messages = [
        SystemMessage(content=PLANNER_SYSTEM),
        HumanMessage(content=PLANNER_HUMAN.format(query=query)),
    ]

    response = retry_with_backoff(lambda: llm.invoke(messages))
    parsed = safe_json_parse(response.content)
    plan = parsed.get("research_plan", {})

    state["research_plan"] = plan
    state["main_topic"] = plan.get("main_topic", query)
    state["key_concepts"] = plan.get("key_concepts", [])
    state["search_queries"] = plan.get("search_queries", [query])

    if query not in state["search_queries"]:
        state["search_queries"].insert(0, query)

    state["status"] = "planning_complete"
    state["logs"].append(
        f"[Planner] Created plan with {len(state['search_queries'])} queries "
        f"and {len(state['key_concepts'])} key concepts."
    )
    return state