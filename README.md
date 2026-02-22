# Agentic AI Service

Minimal, production-shaped Python 3.12 FastAPI service with strict typing and filesystem-based persistence.

## Stack

- Python 3.12
- FastAPI
- uvicorn
- Pydantic v2 (contracts as source of truth)
- pytest

## Project Structure

```text
app/
  main.py
  core/
    config.py
    logging.py
    audit.py
  models/
    contracts.py
  orchestrator/
  agents/
  rag/
  tools/
audit/
state/pending/
state/completed/
data/policies/
tests/
pyproject.toml
README.md
```

## Quick Start

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
uvicorn app.main:app --reload
```

## Constraints Implemented

- Runtime dependencies are limited to `fastapi`, `uvicorn`, and `pydantic`.
- Type hints are present across all source files.
- No external services are required.
- Service runs locally with a single command:

```bash
uvicorn app.main:app --reload
```

## Lab 1 Highlights

- `POST /request` creates a `DecisionPacket` with UUID `request_id` and `trace_id`.
- Decision packets persist to `state/pending/` or `state/completed/` based on `approval_required`.
- Audit events are written to `audit/audit.jsonl` as JSON Lines.
- Audit payloads are redacted for emails, 10+ digit sequences, `sk-...` keys, and `Bearer ...` tokens.
