# AI Toolkit — Multi-Utility Chatbot & Blog Writing Agent

A unified Streamlit application combining two independent LangGraph-powered AI systems in one interface:

- **💬 Multi-Utility RAG Chatbot** — Conversational agent with PDF ingestion, web search, stock price lookup, and calculator tools. Persistent multi-thread memory via SQLite.
- **✍️ Blog Writing Agent** — Autonomous multi-agent pipeline that researches, plans, writes, and illustrates full technical blog posts end-to-end.

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Tech Stack](#tech-stack)
3. [State Graphs](#state-graphs)
   - [Chatbot State Graph](#1-chatbot-state-graph)
   - [Blog Writer State Graph](#2-blog-writer-state-graph)
   - [Blog Writer Reducer Subgraph](#3-blog-writer-reducer-subgraph-image-pipeline)
4. [State Schemas](#state-schemas)
5. [Installation](#installation)
6. [Configuration — Environment Variables](#configuration--environment-variables)
7. [Running Locally](#running-locally)
8. [Deploying to Streamlit Cloud](#deploying-to-streamlit-cloud)
9. [Feature Overview](#feature-overview)
10. [Architecture Notes](#architecture-notes)

---

## Project Structure

```
your-repo/
│
├── combined_frontend.py          # ← Single Streamlit entry point (run this)
├── langgraph_rag_backend_5.py    # Chatbot backend (LangGraph + FAISS + SQLite)
├── bwa_backend.py                # Blog Writer backend (LangGraph multi-agent)
│
├── requirements.txt
├── .gitignore
├── .env                          # ← LOCAL ONLY — never commit this
│
├── chatbot.db                    # Auto-created: SQLite checkpoint store
└── images/                       # Auto-created: generated blog images
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| Agent Orchestration | LangGraph |
| LLM | OpenAI GPT-4o-mini / GPT-4.1-mini |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector Store | FAISS (in-memory, per thread) |
| PDF Loader | LangChain `PyPDFLoader` |
| Web Search | DuckDuckGo (chatbot), Tavily (blog research) |
| Memory / Checkpointing | SQLite (`langgraph.checkpoint.sqlite`) |
| Image Generation | Google Gemini `gemini-2.5-flash-image` |
| Environment | `python-dotenv` |

---

## State Graphs

### 1. Chatbot State Graph

The chatbot uses a **ReAct-style loop**: the LLM decides whether to call a tool or reply directly. If a tool is called, the result is fed back to the LLM for a final answer.

```mermaid
flowchart TD
    START([__START__]) --> chat_node

    chat_node["chat_node\n─────────────\nSystemMessage + history\n→ LLM with bound tools\n→ AIMessage or ToolCall"]

    chat_node -->|tools_condition| decision{Has tool call?}

    decision -->|Yes| tools["tools\n─────────────\nToolNode dispatcher\n• DuckDuckGoSearchRun\n• get_stock_price\n• calculator\n• rag_tool"]

    tools -->|ToolMessage appended| chat_node

    decision -->|No — final AIMessage| END([__END__])
```

**Key behaviours:**

- Every conversation turn is a `thread_id`-scoped LangGraph invocation. SQLite checkpointer persists full message history between turns.
- `rag_tool` looks up `_THREAD_RETRIEVERS[thread_id]` — a per-thread FAISS index built at PDF upload time.
- The loop only terminates when the LLM emits an `AIMessage` with no tool calls.

---

**Chatbot Node Detail**

```mermaid
flowchart LR
    subgraph chat_node["chat_node (LLM Node)"]
        direction TB
        A["Extract thread_id\nfrom config"] --> B["Build SystemMessage\nwith thread_id hint"]
        B --> C["Prepend SystemMessage\nto state.messages"]
        C --> D["llm_with_tools.invoke()"]
        D --> E["Return AIMessage\n(text or tool_calls)"]
    end
```

---

### 2. Blog Writer State Graph

The Blog Writer is a **multi-agent fanout pipeline**. The orchestrator creates a plan with N tasks, which are dispatched in parallel to N worker agents. Their outputs are gathered and passed to the reducer subgraph for final assembly.

```mermaid
flowchart TD
    START([__START__]) --> router

    router["router\n─────────────\nAnalyse topic recency\n→ RouterDecision\nmode + queries"]

    router --> route_decision{needs_research?}

    route_decision -->|True — hybrid or open_book| research
    route_decision -->|False — closed_book| orchestrator

    research["research\n─────────────\nTavily multi-query search\n→ LLM extracts EvidenceItems\n→ Dedup + recency filter"]

    research --> orchestrator

    orchestrator["orchestrator\n─────────────\nLLM with structured output\n→ Plan schema\n(blog_title, tasks[])"]

    orchestrator -->|fanout: one Send per task| worker

    worker["worker\n─────────────\nParallel — N instances\nEach writes one section\n→ section Markdown"]

    worker -->|sections accumulated via operator.add| reducer

    subgraph reducer["reducer (subgraph)"]
        direction TB
        M["merge_content\nSort + join sections\n→ merged_md"]
        I["decide_images\nLLM plans up to 3 images\nInserts placeholders"]
        G["generate_and_place_images\nGemini image gen\nReplaces placeholders"]
        M --> I --> G
    end

    reducer --> END([__END__])
```

---

**Router Decision Logic**

```mermaid
flowchart LR
    topic["Topic + As-of date"] --> llm_router["LLM Router\nRouterDecision schema"]

    llm_router --> closed_book["closed_book\n─────────\nEvergreen concepts\nrecency_days = 3650"]
    llm_router --> hybrid["hybrid\n─────────\nEvergreen + recent tools\nrecency_days = 45"]
    llm_router --> open_book["open_book\n─────────\nNews / pricing / policy\nrecency_days = 7"]

    closed_book -->|needs_research=False| orchestrator
    hybrid      -->|needs_research=True| research_node
    open_book   -->|needs_research=True| research_node
```

---

**Orchestrator → Fanout → Workers**

```mermaid
flowchart TD
    orchestrator["Orchestrator\nPlan: 5–9 Task objects"]

    orchestrator -->|Send task_1| W1["Worker 1\nSection 1 .md"]
    orchestrator -->|Send task_2| W2["Worker 2\nSection 2 .md"]
    orchestrator -->|Send task_N| WN["Worker N\nSection N .md"]

    W1 & W2 & WN -->|Annotated add — all sections collected| reducer["Reducer Subgraph"]
```

> Workers run **concurrently**. Each receives its own `Task`, the full `Plan`, and all `Evidence`. The `sections` field on `State` uses `Annotated[List, operator.add]` so results accumulate automatically regardless of completion order.

---

### 3. Blog Writer Reducer Subgraph (Image Pipeline)

After all workers complete, the reducer subgraph assembles and illustrates the final blog post in three sequential steps.

```mermaid
flowchart TD
    START([__START__]) --> merge_content

    merge_content["merge_content\n─────────────────────\nSort sections by task.id\nJoin into one Markdown body\nPrepend # blog_title\n→ merged_md"]

    merge_content --> decide_images

    decide_images["decide_images\n─────────────────────\nLLM with GlobalImagePlan schema\nDecides: 0–3 images needed?\nInserts placeholders: IMAGE_1 …IMAGE_3\nProduces ImageSpec per image\n→ md_with_placeholders + image_specs"]

    decide_images --> generate_and_place_images

    generate_and_place_images["generate_and_place_images\n─────────────────────────────\nFor each ImageSpec:\n  • Call Gemini image generation\n  • Save PNG to images/\n  • Replace placeholder with ![alt](path)\nFallback: blockquote if gen fails\nWrite final .md file to disk\n→ final"]

    generate_and_place_images --> END([__END__])
```

---

## State Schemas

### ChatState — Chatbot

```python
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    # add_messages reducer: new messages are appended, not replaced
```

| Field | Type | Description |
|---|---|---|
| `messages` | `list[BaseMessage]` | Full conversation history. `HumanMessage`, `AIMessage`, `ToolMessage`. Scoped per `thread_id`. |

---

### State — Blog Writer

```python
class State(TypedDict):
    # Input
    topic: str
    as_of: str                          # ISO date string

    # Set by router
    mode: str                           # "closed_book" | "hybrid" | "open_book"
    needs_research: bool
    queries: List[str]
    recency_days: int

    # Set by research
    evidence: List[EvidenceItem]

    # Set by orchestrator
    plan: Optional[Plan]

    # Accumulated by workers (parallel fanout)
    sections: Annotated[List[tuple[int, str]], operator.add]

    # Set by reducer subgraph
    merged_md: str
    md_with_placeholders: str
    image_specs: List[dict]
    final: str                          # Final assembled Markdown
```

---

### Key Pydantic Schemas

```
Plan
 ├── blog_title: str
 ├── audience: str
 ├── tone: str
 ├── blog_kind: "explainer" | "tutorial" | "news_roundup" | "comparison" | "system_design"
 ├── constraints: List[str]
 └── tasks: List[Task]
       ├── id: int
       ├── title: str
       ├── goal: str
       ├── bullets: List[str]           # 3–6 items
       ├── target_words: int
       ├── tags: List[str]
       ├── requires_research: bool
       ├── requires_citations: bool
       └── requires_code: bool

EvidenceItem
 ├── title: str
 ├── url: str
 ├── published_at: Optional[str]
 ├── snippet: Optional[str]
 └── source: Optional[str]

ImageSpec
 ├── placeholder: str                   # e.g. "[[IMAGE_1]]"
 ├── filename: str                      # saved under images/
 ├── alt: str
 ├── caption: str
 ├── prompt: str
 ├── size: "1024x1024" | "1024x1536" | "1536x1024"
 └── quality: "low" | "medium" | "high"
```

---

## Installation

```bash
# 1. Clone the repo
git clone https://github.com/Nihal108-bi/AgentForge-RAG-Chatbot-Autonomous-Blog-Writer.git
cd your-repo

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

**requirements.txt**

```
streamlit
langchain-core
langchain-openai
langchain-community
langchain-text-splitters
langgraph
faiss-cpu
pypdf
python-dotenv
pydantic
pandas
requests
google-genai
```

---

## Configuration — Environment Variables

Create a `.env` file in the project root (never commit this):

```env
# Required — OpenAI (LLM + embeddings for both tools)
OPENAI_API_KEY=sk-...

# Required for Blog Writer research (hybrid / open_book topics)
TAVILY_API_KEY=tvly-...

# Required for Blog Writer image generation
GOOGLE_API_KEY=AI...
```

| Variable | Used by | Required? |
|---|---|---|
| `OPENAI_API_KEY` | Chatbot + Blog Writer | ✅ Yes |
| `TAVILY_API_KEY` | Blog Writer (research node) | ⚠️ Only for researched topics |
| `GOOGLE_API_KEY` | Blog Writer (image generation) | ⚠️ Only if images needed |

> If `TAVILY_API_KEY` is missing, the research node returns empty evidence and the blog is written in `closed_book` mode. If `GOOGLE_API_KEY` is missing, image placeholders are replaced with a fallback blockquote.

---

## Running Locally

```bash
streamlit run combined_frontend.py
```

The app opens at `http://localhost:8501`. Use the sidebar radio to switch between **💬 Chatbot** and **✍️ Blog Writer**.

---

## Deploying to Streamlit Cloud

### Step 1 — Push to GitHub

Ensure your `.gitignore` excludes sensitive and ephemeral files:

```gitignore
.env
chatbot.db
images/
__pycache__/
*.pyc
*.pyo
```

Push all Python files and `requirements.txt`.

### Step 2 — Create the app on Streamlit Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **"New app"**.
3. Select your repository and branch.
4. Set **Main file path** to: `combined_frontend.py`

### Step 3 — Add Secrets

In the app settings panel, go to **Settings → Secrets** and paste:

```toml
OPENAI_API_KEY = "sk-..."
TAVILY_API_KEY = "tvly-..."
GOOGLE_API_KEY = "AI..."
```

Streamlit Cloud injects these as environment variables — `python-dotenv` reads them automatically.

### Step 4 — Deploy

Click **Deploy**. The first build takes a few minutes while packages install.

> **Note on persistence:** `chatbot.db` is recreated fresh on every container restart (Streamlit Cloud is ephemeral). Thread history will not survive restarts. For persistent memory, replace `SqliteSaver` with `PostgresSaver` from `langgraph-checkpoint-postgres` and connect a hosted Postgres instance.

---

## Feature Overview

### 💬 Chatbot

| Feature | Detail |
|---|---|
| Multi-turn memory | SQLite-backed checkpointer; full history per `thread_id` |
| PDF RAG | Upload any PDF; FAISS index built per thread; `rag_tool` retrieves top-4 chunks |
| Web search | DuckDuckGo live search via `DuckDuckGoSearchRun` |
| Stock prices | Alpha Vantage `GLOBAL_QUOTE` endpoint |
| Calculator | Four arithmetic operations with error handling |
| Thread management | Create new threads, browse past threads in sidebar |
| Streaming | Token-by-token streaming with live tool-use status indicators |

### ✍️ Blog Writer

| Feature | Detail |
|---|---|
| Smart routing | Auto-detects if topic needs live research (`closed_book` / `hybrid` / `open_book`) |
| Web research | Tavily multi-query search; LLM extracts and deduplicates evidence |
| Structured planning | Generates a full `Plan` with 5–9 typed, tagged tasks |
| Parallel writing | All sections written concurrently via LangGraph `Send` fanout |
| Image generation | Gemini generates up to 3 contextual diagrams per blog post |
| Downloads | Markdown file, or full ZIP bundle (MD + images) |
| Past blogs | Loads any previously saved `.md` file from disk |
| Progress streaming | Live node-by-node progress with JSON state summary |

---

## Architecture Notes

**Why two separate backends?**
Both systems share zero state. The chatbot is stateful and conversational (SQLite checkpointer, per-thread FAISS). The Blog Writer is a stateless batch pipeline (runs once per topic, no checkpointing). Keeping them in separate files makes each independently testable and deployable.

**Why `operator.add` on `sections`?**
LangGraph's `Send` API dispatches one message per task to the `worker` node, running them concurrently. Each worker returns `{"sections": [(task_id, markdown)]}`. The `Annotated[List, operator.add]` reducer appends all results into a single list regardless of completion order. `merge_content` then sorts by `task_id` to restore the correct sequence.

**Why per-thread FAISS (not a shared vector store)?**
Each chat conversation may have a completely different PDF. A shared vector store would contaminate retrieval across threads. In-memory per-thread FAISS ensures strict isolation with no cross-thread leakage.