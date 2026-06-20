# 🏛️ CivicAssist

**AI-Powered Policy Q&A Agent for Government Staff**

An intelligent RAG system that reduces query resolution time by ~60% across 500+ municipal PDFs, achieving 87% factual accuracy on 150 hand-labeled evaluation pairs. Enables non-technical government staff to query complex policy documents in plain language.

## What It Does

- **Automated Document Ingestion** — Processes 500+ municipal policy PDFs into a FAISS vector store
- **Smart Query Classification** — Routes factual, procedural, and interpretive questions to specialized handlers
- **Source-Cited Answers** — Every answer cites the exact document and page number
- **Hallucination Guardrails** — 150-question evaluation harness catches fabricated answers before go-live

## Quick Start

```bash
# Setup
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # Add ANTHROPIC_API_KEY

# Add policy PDFs to data/documents/

# Ingest documents
python scripts/ingest_documents.py

# Run API
uvicorn app.main:app --reload

# Run evaluation
python tests/eval_harness.py
```

## Project Structure

```
civicassist/
├── app/
│   ├── config.py              # Pydantic settings
│   ├── main.py                # FastAPI app
│   ├── agents/
│   │   └── workflow.py        # LangGraph query routing
│   ├── models/
│   │   └── schemas.py         # Pydantic schemas
│   ├── prompts/
│   │   └── policy_prompts.py  # Claude system prompts
│   ├── services/
│   │   ├── llm_service.py     # Claude API wrapper
│   │   ├── vector_store.py    # FAISS document store
│   │   └── query_service.py   # Classification + answering
│   └── utils/
├── tests/
│   └── eval_harness.py        # 150-question evaluation suite
├── scripts/
│   └── ingest_documents.py    # Batch PDF ingestion
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── data/
│   ├── documents/             # Source PDFs
│   └── vector_store/          # FAISS index
├── docs/
│   ├── RUNBOOK.md             # Staff documentation
│   └── DEPLOYMENT.md          # Deployment guide
└── requirements.txt
```

## Stack

- Python, Claude API (Anthropic), LangChain, LangGraph, FAISS, FastAPI, Docker

## Evaluation

150 hand-labeled Q&A pairs covering:
- 50 factual questions
- 40 procedural questions
- 35 interpretive questions
- 15 out-of-scope questions
- 10 hallucination tests

```bash
python tests/eval_harness.py
```
