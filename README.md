# Reliable RAG Evaluation Framework

[![Research prototype tests](https://github.com/Viv786ek/reliable-rag-evaluation-framework/actions/workflows/tests.yml/badge.svg)](https://github.com/Viv786ek/reliable-rag-evaluation-framework/actions/workflows/tests.yml)

A research prototype for comparing retrieval, reranking, and answer evaluation on a synthetic enterprise policy corpus. The FastAPI service runs offline by default and also supports PostgreSQL with pgvector and optional transformer models.

## Quick start

Use Python 3.11 or newer. From the repository root, create an environment and install the project.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[test]'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m raglab.experiment --output results/offline.json
.\.venv\Scripts\python.exe -m uvicorn raglab.api:app --reload
```

On macOS or Linux, use `.venv/bin/python` in place of the Windows interpreter path. Open [the API documentation](http://127.0.0.1:8000/docs) after starting the server.

## What is included

- Lexical BM25, deterministic hashed vectors, optional sentence embeddings, reciprocal rank fusion, and an optional cross-encoder.
- PostgreSQL full-text search and pgvector cosine search, with a separate in-memory backend for offline experiments.
- Recall, precision, MRR, NDCG, lexical answer relevance, and exact-match groundedness and unsupported-claim proxies.
- A human feedback queue with ratings and review state, stored in SQLite or PostgreSQL.
- Twenty-two synthetic documents and twenty labeled questions, plus [experiment outputs](results/).

The answerer extracts one sentence from retrieved documents. The service can also evaluate answers supplied by another system. Exact-match groundedness is a conservative proxy and cannot establish factual correctness.

## PostgreSQL and pgvector

Start the local database with Docker Compose, then initialize and seed it. The credentials below are for the included local example.

```powershell
docker compose up -d --wait
$env:RAGLAB_BACKEND = 'postgres'
$env:RAGLAB_DATABASE_URL = 'postgresql://raglab:raglab_local@localhost:5432/raglab'
.\.venv\Scripts\python.exe -m raglab.manage init-db
.\.venv\Scripts\python.exe -m raglab.manage seed
.\.venv\Scripts\python.exe -m uvicorn raglab.api:app
```

Seeding upserts the bundled documents. The database records the embedding configuration and rejects mismatches. Use a separate database when changing the embedding model. PostgreSQL full-text ranking uses `ts_rank_cd`, so its lexical results can differ from the offline BM25 baseline.

## Transformer experiment

Install the optional models extra. The first run downloads public model weights and requires network access.

```powershell
.\.venv\Scripts\python.exe -m pip install -c requirements-research.txt -e '.[models,test]'
$env:RAGLAB_BACKEND = 'memory'
$env:RAGLAB_EMBEDDING = 'sentence'
$env:RAGLAB_EMBED_REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
$env:RAGLAB_CROSS_REVISION = '233902d25c440f23af6f7d6e94d2946bac0bee0a'
.\.venv\Scripts\python.exe -m raglab.experiment --reranker cross --output results/transformer.json
```

For API requests with `"rerank": true`, set `RAGLAB_RERANKER` to `cross` to use the cross-encoder. Its default is `overlap`, a lightweight lexical comparator. Set `RAGLAB_EMBEDDING` to `hash` to return to the offline baseline. Clear environment variables when switching back to a fresh default session.

## API examples

The following requests can be sent from the interactive API documentation or an HTTP client.

```json
{"query":"How early should I book an international flight?","mode":"hybrid","k":3,"candidates":10,"rerank":true}
```

Send the request to `POST /search` or `POST /answer`. Use `POST /evaluate` to score an answer against supplied contexts and optional relevance judgments. Use `POST /documents` to upsert documents. Submit a rating with `POST /feedback`, inspect the queue with `GET /feedback`, and mark a record reviewed with `PATCH /feedback/{id}/review`.

## Research materials

- [Architecture and API behavior](docs/architecture.md)
- [Experiment protocol and metric definitions](docs/experiments.md)
- [Technical research report](docs/research-report.md)
- [Synthetic evaluation dataset](data/)
- [Offline hashed-vector results](results/offline.json)
- [Pinned transformer and cross-encoder results](results/transformer.json)

This is a local research prototype. Review the [limitations](docs/research-report.md) before interpreting its scores or deploying it beyond a trusted environment.
