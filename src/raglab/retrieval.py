"""Retrieval orchestration with interchangeable storage backends."""

from typing import Literal, Protocol

from .domain import Document, Hit
from .embeddings import Embedder, cosine
from .fusion import reciprocal_rank_fusion
from .lexical import bm25
from .rerank import Reranker

Mode = Literal["lexical", "dense", "hybrid"]


class SearchStore(Protocol):
    def lexical(self, query: str, limit: int) -> list[Hit]: ...
    def dense(self, vector: list[float], limit: int) -> list[Hit]: ...
    def upsert(self, documents: list[Document]) -> None: ...


class MemoryStore:
    def __init__(self, embedder: Embedder, documents: list[Document] | None = None):
        self.embedder = embedder
        self.documents: dict[str, Document] = {}
        self.vectors: dict[str, list[float]] = {}
        self.upsert(documents or [])

    def upsert(self, documents: list[Document]) -> None:
        for doc in documents:
            vector = self.embedder.encode(doc.title + " " + doc.text)
            self.documents[doc.id] = doc
            self.vectors[doc.id] = vector

    def lexical(self, query: str, limit: int) -> list[Hit]:
        return bm25(query, list(self.documents.values()))[:limit]

    def dense(self, vector: list[float], limit: int) -> list[Hit]:
        hits = [Hit(doc, cosine(vector, self.vectors[key])) for key, doc in self.documents.items()]
        return sorted(hits, key=lambda hit: (-hit.score, hit.document.id))[:limit]


class Retriever:
    def __init__(self, store: SearchStore, embedder: Embedder):
        self.store = store
        self.embedder = embedder

    def search(self, query: str, mode: Mode = "hybrid", k: int = 5, candidates: int = 20, reranker: Reranker | None = None) -> list[Hit]:
        if k < 1 or candidates < k:
            raise ValueError("Require 1 <= k <= candidates")
        if mode == "lexical":
            hits = self.store.lexical(query, candidates)
        elif mode == "dense":
            hits = self.store.dense(self.embedder.encode(query), candidates)
        elif mode == "hybrid":
            lexical = self.store.lexical(query, candidates)
            dense = self.store.dense(self.embedder.encode(query), candidates)
            hits = reciprocal_rank_fusion([lexical, dense])[:candidates]
        else:
            raise ValueError(f"Unknown retrieval mode {mode}")
        if reranker is not None:
            hits = reranker.rerank(query, hits)
        return hits[:k]
