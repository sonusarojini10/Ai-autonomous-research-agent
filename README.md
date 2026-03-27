# 🔬 AI Autonomous Research Agent

> A production-quality, multi-agent research pipeline built with **LangChain**, **LangGraph**, and **Streamlit**. The system autonomously searches the web, extracts insights, synthesises knowledge, and generates a structured research report — all from a single user query.

---

## 🏗️ Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│                     LangGraph State Machine                     │
│                                                                 │
│  ┌───────────┐    ┌──────────┐    ┌─────────────┐              │
│  │  Planner  │───▶│  Search  │───▶│ Summarizer  │              │
│  │   Agent   │    │  Agent   │    │    Agent    │              │
│  └───────────┘    └──────────┘    └─────────────┘              │
│       │                │                 │                     │
│  Research Plan    Web Sources       Per-source                 │
│  Key Concepts     Raw Content       Insights                   │
│  Search Queries                     Findings                   │
│                                         │                      │
│                              ┌──────────────────┐             │
│                              │   Knowledge       │             │
│                              │   Aggregator      │             │
│                              └──────────────────┘             │
│                                         │                      │
│                                  Merged Knowledge              │
│                                         │                      │
│                              ┌──────────────────┐             │
│                              │  Report Generator │             │
│                              └──────────────────┘             │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
Structured Markdown Research Report
```

---

## 🤖 Agent Descriptions

| Agent | File | Responsibility |
|---|---|---|
| **Planner** | `agents/planner_agent.py` | Parses user query → research plan, key concepts, targeted search queries |
| **Search** | `agents/search_agent.py` | Executes search queries via DuckDuckGo / Tavily; fetches full page content |
| **Summarizer** | `agents/summarizer_agent.py` | Per-source LLM extraction of findings, technologies, and concise summary |
| **Aggregator** | `agents/report_agent.py` | Merges all source summaries into a de-duplicated knowledge base |
| **Reporter** | `agents/report_agent.py` | Generates final structured markdown report with 7 sections |

---

## 📂 Project Structure

```
ai-autonomous-research-agent/
├── app.py                     # Streamlit UI entry point
├── requirements.txt
├── .env.example               # Environment variable template
├── README.md
│
├── agents/
│   ├── planner_agent.py       # Step 1: Research plan
│   ├── search_agent.py        # Step 2: Web retrieval
│   ├── summarizer_agent.py    # Step 3: Per-source summarisation
│   └── report_agent.py        # Step 4+5: Aggregation & report generation
│
├── graph/
│   ├── state.py               # ResearchState TypedDict
│   └── research_graph.py      # LangGraph workflow builder
│
├── tools/
│   └── web_search.py          # DuckDuckGo / Tavily search + page fetcher
│
└── utils/
    ├── prompts.py             # All LLM prompts (centralised)
    └── helpers.py             # JSON parsing, truncation, env helpers
```

---

## 🚀 Quick Start

### 1. Clone and install

```bash
git clone https://github.com/your-org/ai-autonomous-research-agent.git
cd ai-autonomous-research-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

**Required:**
- `OPENAI_API_KEY` — from https://platform.openai.com/api-keys

**Optional (better search quality):**
- `TAVILY_API_KEY` — from https://tavily.com (free tier available)

### 3. Run the Streamlit app

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

---

## 💡 Example Usage

### Via Streamlit UI
1. Enter your OpenAI API key in the sidebar
2. Type (or click) a research query, e.g.:
   - *"Latest deep learning techniques for plant disease detection"*
   - *"State of the art in LLM alignment 2024"*
3. Click **Run Research Agent**
4. View the report, plan, and source summaries across tabs

### Programmatic usage

```python
from langchain_openai import ChatOpenAI
from graph.research_graph import run_research_pipeline

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
result = run_research_pipeline(
    "Latest techniques for plant disease detection using deep learning",
    llm
)

print(result["final_report"])
```

---

## 🔧 Configuration Options

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | — | **Required.** OpenAI API key |
| `TAVILY_API_KEY` | — | Optional. Falls back to DuckDuckGo |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model name |
| `LLM_TEMPERATURE` | `0.3` | Response randomness |
| `SEARCH_MAX_RESULTS` | `5` | Results per query |
| `MAX_PAGE_CHARS` | `3000` | Max chars extracted per webpage |

---

## 🧩 LangGraph Workflow Explained

LangGraph treats the research pipeline as a **directed acyclic graph (DAG)**
of stateful nodes. Each node:
1. Receives the full `ResearchState` dict
2. Performs its specific task (plan / search / summarise / aggregate / report)
3. Mutates state by adding its outputs
4. Returns the updated state to the next node

The `ResearchState` TypedDict acts as a **shared blackboard** — no node needs
to know about the others; it only reads the keys it needs and writes new keys.

This architecture makes it trivial to:
- Add new nodes (e.g. a fact-checker between summariser and aggregator)
- Branch conditionally (e.g. re-search if too few sources found)
- Swap individual agents without touching the rest of the pipeline

---

## 📊 Report Output Structure

The generated report always contains:

1. **Executive Summary**
2. **Key Concepts & Definitions**
3. **Important Findings**
4. **Technologies & Methods Identified**
5. **Source Analysis**
6. **Synthesised Conclusions**
7. **Recommendations for Further Research**

---

## 🛠️ Tech Stack

| Technology | Role |
|---|---|
| [LangChain](https://python.langchain.com) | LLM orchestration, prompt templates |
| [LangGraph](https://langchain-ai.github.io/langgraph/) | Stateful multi-agent workflow |
| [OpenAI GPT](https://platform.openai.com) | Language model backbone |
| [DuckDuckGo Search](https://pypi.org/project/duckduckgo-search/) | Free web search (no key) |
| [Tavily Search](https://tavily.com) | Premium web search (optional) |
| [BeautifulSoup4](https://www.crummy.com/software/BeautifulSoup/) | HTML content extraction |
| [Streamlit](https://streamlit.io) | Web UI |

---

## 📸 Screenshots

_Add screenshots here after running the application._

---

## 🤝 Contributing

Pull requests welcome. For major changes, open an issue first.

## 📄 License

MIT
