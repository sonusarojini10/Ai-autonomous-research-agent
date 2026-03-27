from __future__ import annotations
from langchain_core.messages import HumanMessage, SystemMessage
from graph.state import ResearchState
from tools.web_search import SearchResult
from utils.helpers import safe_json_parse
from utils.prompts import SUMMARIZER_SYSTEM, SUMMARIZER_HUMAN
from utils.retry import retry_with_backoff


def summarizer_agent(state: ResearchState, llm) -> ResearchState:
    raw_results: list[SearchResult] = state.get("raw_search_results", [])
    topic: str = state.get("main_topic", state["query"])
    summaries: list[dict] = []

    for result in raw_results:
        content = (result.content or result.snippet or "").strip()
        if len(content) < 100:
            state["logs"].append(f"[Summarizer] Skipping {result.url[:60]} — too little content.")
            continue

        state["logs"].append(f"[Summarizer] Processing: {result.url[:70]}")

        try:
            messages = [
                SystemMessage(content=SUMMARIZER_SYSTEM),
                HumanMessage(content=SUMMARIZER_HUMAN.format(
                    topic=topic, url=result.url, content=content,
                )),
            ]
            response = retry_with_backoff(lambda: llm.invoke(messages))
            parsed = safe_json_parse(response.content)
            parsed["source_url"] = parsed.get("source_url") or result.url
            parsed["title"] = result.title
            summaries.append(parsed)

        except Exception as e:
            state["logs"].append(f"[Summarizer] ERROR on {result.url}: {e}")
            summaries.append({
                "source_url": result.url,
                "title": result.title,
                "key_findings": [],
                "technologies_mentioned": [],
                "summary": result.snippet or "Could not summarise this source.",
            })

    state["source_summaries"] = summaries
    state["status"] = "summarization_complete"
    state["logs"].append(f"[Summarizer] Produced summaries for {len(summaries)} sources.")
    return state