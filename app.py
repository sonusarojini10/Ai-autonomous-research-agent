from __future__ import annotations
import os
import time
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from graph.research_graph import run_research_pipeline
from utils.helpers import load_env

load_env()

st.set_page_config(page_title="AI Research Agent", page_icon="🔬", layout="wide")

with st.sidebar:
    st.title("⚙️ Configuration")
    st.markdown("---")
    api_key = st.text_input(
        "Gemini API Key",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Free key from aistudio.google.com",
    )
    model_name = st.selectbox(
        "Gemini Model",
        ["gemini-2.0-flash", "gemini-2.5-flash-preview-04-17", "gemini-2.5-pro-preview-03-25"],
        index=0,
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.3, 0.1)
    max_results = st.slider("Search Results per Query", 2, 8, 4)
    st.markdown("---")
    st.info(
        "Pipeline:\n\n"
        "1. 🧠 Planner\n2. 🔍 Search\n3. 📄 Summarizer\n"
        "4. 🔗 Aggregator\n5. 📝 Reporter"
    )
    st.markdown("🔑 [Get free key](https://aistudio.google.com)")

st.title("🔬 AI Autonomous Research Agent")
st.markdown("Enter a topic — the agent searches the web and writes a structured report.")

examples = [
    "Latest deep learning techniques for plant disease detection",
    "Recent advances in quantum computing error correction",
    "State of the art in LLM alignment methods 2024",
    "Best practices for deploying LLMs in production",
]
cols = st.columns(2)
for i, ex in enumerate(examples):
    if cols[i % 2].button(f"📌 {ex[:50]}...", key=f"ex_{i}", use_container_width=True):
        st.session_state["prefill_query"] = ex

prefill = st.session_state.pop("prefill_query", "")
query = st.text_area("Research Query", value=prefill, height=90,
                     placeholder="e.g. Latest techniques for plant disease detection")
run_btn = st.button("🚀 Run Research Agent", type="primary", use_container_width=True)

if run_btn:
    if not query.strip():
        st.warning("Please enter a research query.")
        st.stop()
    if not api_key.strip():
        st.error("Please enter your Gemini API key in the sidebar.\nGet one free at https://aistudio.google.com")
        st.stop()

    os.environ["GEMINI_API_KEY"] = api_key
    os.environ["GOOGLE_API_KEY"] = api_key
    os.environ["SEARCH_MAX_RESULTS"] = str(max_results)

    llm = ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        google_api_key=api_key,
        convert_system_message_to_human=True,
    )

    progress_bar = st.progress(0.05)
    status_text = st.empty()
    status_text.markdown("**🧠 Planner Agent — building research plan…**")

    start_time = time.time()
    with st.spinner("Agent pipeline running… (may take 1-2 mins)"):
        try:
            result = run_research_pipeline(query.strip(), llm)
        except Exception as e:
            st.error(f"Pipeline error: {e}")
            st.stop()

    elapsed = time.time() - start_time
    progress_bar.progress(1.0)
    status_text.markdown(f"✅ **Done in {elapsed:.1f}s**")

    with st.expander("📋 Agent Logs", expanded=False):
        st.text("\n".join(result.get("logs", [])))

    st.markdown("---")
    st.success(f"Done! Analysed **{len(result.get('source_summaries', []))}** sources.")

    tab1, tab2, tab3, tab4 = st.tabs(["📋 Report", "📊 Plan", "🔗 Sources", "🔍 Debug"])

    with tab1:
        report = result.get("final_report", "No report generated.")
        st.markdown(report)
        st.download_button("⬇️ Download Report", data=report,
                           file_name=f"report_{int(time.time())}.md", mime="text/markdown")

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### Key Concepts")
            for c in result.get("key_concepts", []):
                st.markdown(f"- {c}")
        with col2:
            st.markdown("### Search Queries")
            for q in result.get("search_queries", []):
                st.markdown(f"- `{q}`")

    with tab3:
        for i, src in enumerate(result.get("source_summaries", []), 1):
            with st.expander(f"Source {i}: {src.get('title', src.get('source_url',''))[:80]}"):
                st.markdown(f"**URL:** {src.get('source_url','N/A')}")
                st.markdown(f"**Summary:** {src.get('summary','N/A')}")
                for f in src.get("key_findings", []):
                    st.markdown(f"  - {f}")

    with tab4:
        st.text("\n".join(result.get("logs", [])))
        if result.get("aggregated_knowledge"):
            st.json(result["aggregated_knowledge"])