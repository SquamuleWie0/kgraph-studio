# KGraph Studio

KGraph Studio brings two workflows into one web application:

1. **Knowledge Graph Builder** — upload documents, build a traceable graph, and manage immutable graph versions.
2. **Heterogeneous GraphRAG** — search a workspace and ask multi-hop questions with source citations and task logs.

The two workflows currently share one FastAPI service, workspace model, ingestion pipeline, task queue, and authentication layer. They are modules of one product, not separate deployments yet.

## Run locally

Requirements: Python 3.11+, Node.js 20+, and `uv`.

```bash
uv sync
cd web && npm ci && npm run build && cd ..
./kgr web --host 127.0.0.1 --port 8765
```

Open <http://127.0.0.1:8765/>. User workspaces and runtime state are stored locally and are excluded from Git.

For a reverse-proxy subpath deployment such as `https://example.com/kg/`, set `VITE_BASE_PATH=/kg/` when building the frontend; the default build targets the domain root.

## Model configuration

Local document parsing, indexing, browsing, and lexical search do not require an API key. Graph extraction and LLM answers require a server-side OpenAI-compatible provider configuration. Set these only in the server environment; never commit credentials:

```bash
export KG_LLM_BASE_URL="https://openrouter.ai/api/v1"
export KG_LLM_MODEL="your-model-id"
export KG_LLM_API_KEY="your-secret"
export KG_AUTH_USER="your-user"
export KG_AUTH_PASSWORD="use-a-long-random-password"
export KG_AUTH_SECRET="use-a-different-long-random-secret"
```

Remote calls require explicit task confirmation. Health status may show the configured model but does not imply that the model has been called or verified.

## Verify

```bash
PYTHONPATH=src .venv/bin/pytest -q
cd web && npm run build
```

See [`docs/WEB_SYSTEMS.md`](docs/WEB_SYSTEMS.md) for workflow, API, logging, upload limits, and current algorithm boundaries.

## Research boundary

This repository contains the reusable application and retrieval engine only. Benchmark datasets, user uploads, caches, per-question experiment outputs, API receipts, and paper artifacts are intentionally not included. The full research and benchmark-history repository remains `kg-graphrag`.

The current end-to-end answer path uses IRCoT v3 with dense/BM25 retrieval. Graph/PPR retrieval is also available as a separate retrieval option; the current end-to-end answer score must not be represented as evidence of a GraphRAG algorithm gain.
