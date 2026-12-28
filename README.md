# Multi-Agent AI Research Assistant

A modular, LangGraph/CrewAI-inspired **multi-agent orchestration pipeline** that coordinates four specialized agents — **Planner → Retriever → Analyst → Writer** — with a bounded conditional refinement loop and step-by-step observability traces.

Runs **zero-dependency locally** over a built-in technical knowledge base, and defines a clean `SearchTool` protocol so you can plug in web search (e.g., Tavily), arXiv, or a vector database.

## Architecture

```mermaid
flowchart LR
    T["Research Topic"] --> P["PlannerAgent"]
    P --> R["RetrieverAgent"]
    R --> A["AnalystAgent"]
    A -- "Gaps & iter < max" --> R
    A -- "Covered / max reached" --> W["WriterAgent"]
    W --> M["Cited Markdown Brief + Trace"]
```

## Agents

1. **PlannerAgent** — Decomposes the topic into focused sub-questions (architecture, evaluation, risks/guardrails).
2. **RetrieverAgent** — Queries a pluggable `SearchTool`, deduplicates hits, and tracks relevance scores.
3. **AnalystAgent** — Synthesizes claims per sub-question, computes evidence coverage, and flags gaps.
4. **WriterAgent** — Produces a structured, cited Markdown report with a References section and gap notes.

## Quickstart

```bash
git clone https://github.com/aditidhokane/multi-agent-research-assistant.git
cd multi-agent-research-assistant
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Generate a cited research report
PYTHONPATH=src python3 -m research_agents.cli "Production RAG systems with LoRA" -o report.md
```

## Running Tests

```bash
PYTHONPATH=src pytest -v
```

## Optional Production Upgrades

- Implement `SearchTool` against Tavily, Serper, or a FAISS/Pinecone index.
- Replace deterministic claim extraction in `AnalystAgent` / `WriterAgent` with LangGraph + GPT-4o / Claude / Gemini structured outputs.

## Author

**Aditi Dhokane** — AI Engineer · [Portfolio](https://aditidhokane.github.io/) · [LinkedIn](https://www.linkedin.com/in/aditi-dhokane-b09431298/)
