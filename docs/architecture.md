# Architecture

```mermaid
flowchart LR
    Q[Question] --> L[Lexical retrieval]
    Q --> E[Embedding]
    E --> V[Vector retrieval]
    L --> F[Reciprocal rank fusion]
    V --> F
    F --> R[Optional reranker]
    R --> A[Extractive answer and citations]
    A --> M[Evaluation]
    A --> H[Human feedback queue]
    D[(Document store)] --> L
    D --> V
```

## Components

The retriever supports lexical, dense, and hybrid modes. Hybrid mode combines candidate ranks using reciprocal rank fusion with a constant of 60. A reranker scores the fused candidates before the final top K is returned. The cross-encoder scores query and passage pairs jointly. The offline overlap reranker is a separate lexical comparator.

The memory store uses BM25 and cosine similarity over hashed features or sentence embeddings. The PostgreSQL store uses English full-text search with `ts_rank_cd` and pgvector cosine distance. The schema includes GIN and HNSW indexes. All documents are treated as individual passages in this prototype.

The extractive answerer selects a sentence from the retrieved passages and returns its document ID. The evaluation layer accepts external answers as well. Human ratings are stored with a timestamp and review flag. Review marks a pending item as handled without changing its original rating.

## Configuration

| Variable | Values and purpose |
| --- | --- |
| `RAGLAB_BACKEND` | `memory` by default or `postgres` |
| `RAGLAB_DATABASE_URL` | PostgreSQL connection string when using the database backend |
| `RAGLAB_EMBEDDING` | `hash` by default or `sentence` |
| `RAGLAB_EMBED_MODEL` and `RAGLAB_EMBED_REVISION` | Sentence model name and optional revision |
| `RAGLAB_EMBED_MODEL_PATH` | Optional local copy of the named sentence model |
| `RAGLAB_RERANKER` | `overlap` by default or `cross` |
| `RAGLAB_CROSS_MODEL` and `RAGLAB_CROSS_REVISION` | Cross-encoder name and optional revision |
| `RAGLAB_CROSS_MODEL_PATH` | Optional local copy of the named cross-encoder |
| `RAGLAB_FEEDBACK_PATH` | SQLite file path in memory mode |
| `RAGLAB_DATA_DIR` | Override the directory containing the two dataset JSON files |

The vector column expects 384 dimensions. Configure a compatible sentence model and use a separate database for each embedding configuration. The application does not automatically initialize the PostgreSQL schema.

## API behavior

`POST /search` returns scored documents. `POST /answer` adds an extractive answer, citations, and a groundedness result. `POST /evaluate` accepts an answer, contexts, an optional reference, and optional ranked IDs and relevance grades. `POST /documents` upserts passages by ID. The feedback endpoints implement a simple review queue.

The service has no authentication or tenant isolation. Run it on a trusted local interface for research. The memory document store is process-local and is reset when the process restarts. Feedback persists in its configured database.
