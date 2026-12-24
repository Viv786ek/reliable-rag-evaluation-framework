"""Environment-based assembly for the API and command line."""

from dataclasses import dataclass
from functools import cached_property
import os

from .data import load_dataset
from .embeddings import HashEmbedder, SentenceEmbedder
from .feedback import SQLiteFeedback
from .postgres import PostgresStore
from .rerank import CrossEncoderReranker, OverlapReranker
from .retrieval import MemoryStore, Retriever


@dataclass
class Runtime:
    retriever: Retriever
    feedback: object
    backend: str
    reranker_name: str

    @cached_property
    def reranker(self):
        if self.reranker_name == "overlap":
            return OverlapReranker()
        if self.reranker_name == "cross":
            model = os.getenv("RAGLAB_CROSS_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
            return CrossEncoderReranker(os.getenv("RAGLAB_CROSS_MODEL_PATH", model), os.getenv("RAGLAB_CROSS_REVISION"))
        raise ValueError("RAGLAB_RERANKER must be overlap or cross")


def build_runtime(seed_memory: bool = True) -> Runtime:
    embedding = os.getenv("RAGLAB_EMBEDDING", "hash")
    if embedding == "hash":
        embedder, embedding_id = HashEmbedder(), "hash-blake2b-384-v1"
    elif embedding == "sentence":
        model = os.getenv("RAGLAB_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        revision = os.getenv("RAGLAB_EMBED_REVISION")
        source = os.getenv("RAGLAB_EMBED_MODEL_PATH", model)
        embedder, embedding_id = SentenceEmbedder(source, revision), f"sentence:{model}@{revision or 'default'}"
    else:
        raise ValueError("RAGLAB_EMBEDDING must be hash or sentence")
    backend = os.getenv("RAGLAB_BACKEND", "memory")
    if backend == "memory":
        store = MemoryStore(embedder, load_dataset()[0] if seed_memory else [])
        feedback = SQLiteFeedback(os.getenv("RAGLAB_FEEDBACK_PATH", ".raglab-feedback.sqlite3"))
    elif backend == "postgres":
        dsn = os.environ.get("RAGLAB_DATABASE_URL")
        if not dsn:
            raise ValueError("RAGLAB_DATABASE_URL is required for PostgreSQL")
        store = PostgresStore(dsn, embedder, embedding_id)
        feedback = store
    else:
        raise ValueError("RAGLAB_BACKEND must be memory or postgres")
    reranker = os.getenv("RAGLAB_RERANKER", "overlap")
    if reranker not in {"overlap", "cross"}:
        raise ValueError("RAGLAB_RERANKER must be overlap or cross")
    return Runtime(Retriever(store, embedder), feedback, backend, reranker)
