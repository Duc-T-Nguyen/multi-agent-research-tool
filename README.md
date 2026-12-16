# Multi-Agent Research System (LangGraph + OpenAI)

Stateful multi-agent research workflow coordinating a **Planner**, parallel **Searcher** workers (`Send` API), **Summarizer** (fan-in), **Critic** (split routing + deterministic citation check), and a **Human-in-the-Loop (HITL)** approval gate with durable SQLite/Postgres checkpointing.

> **Non-Technical & Cost Guide:** See [docs/EXECUTIVE_OVERVIEW.md](docs/EXECUTIVE_OVERVIEW.md) for a plain-English overview and per-report / monthly budget breakdown.

## Project Layout

```text
multi-agent-research/
├── multi-agent-research.code-workspace   # Open this file in VS Code
├── .vscode/                              # Interpreter, Ruff, Pytest, Debug configs
├── pyproject.toml
├── .env.example
├── docs/
│   └── EXECUTIVE_OVERVIEW.md             # Plain-English overview & cost guide
├── src/research_agent/
│   ├── config.py                         # Env settings (models, caps, DB URI)
│   ├── schemas.py                        # OpenAI structured output Pydantic schemas
│   ├── state.py                          # ResearchState + deduplicating fan-in reducer
│   ├── search.py                         # Modular SearchBackend protocol + adapters
│   ├── nodes.py                          # Sub-agent nodes & split routing logic
│   ├── graph.py                          # StateGraph assembly
│   ├── persistence.py                    # SqliteSaver (dev) / PostgresSaver (prod)
│   └── main.py                           # CLI runner with HITL pause/resume
└── tests/
    └── test_graph_logic.py               # Unit tests for reducers, routing, loop cap
```

## Quick Start in VS Code

1. Open `multi-agent-research.code-workspace` in VS Code (`File -> Open Workspace from File...`).
2. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"
   # For production Postgres checkpointing:
   # pip install -e ".[postgres]"
   ```
3. Copy `.env.example` to `.env` and add your `OPENAI_API_KEY`:
   ```bash
   cp .env.example .env
   ```
4. Run tests:
   ```bash
   pytest -v
   ```
5. Run the interactive CLI (or press **F5** in VS Code using **Run Research Agent Demo**):
   ```bash
   research-agent "Production multi-agent architectures for enterprise RAG"
   ```
