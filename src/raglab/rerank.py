"""Pairwise cross-encoder reranking and a transparent offline comparator."""

from typing import Protocol

from .domain import Hit
from .tokens import tokenize


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]: ...


class OverlapReranker:
    """A lexical comparator, distinct from a trained cross-encoder."""

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        terms = set(tokenize(query))
        rescored = [Hit(hit.document, len(terms & set(tokenize(hit.document.title + " " + hit.document.text))) / (len(terms) or 1)) for hit in hits]
        return sorted(rescored, key=lambda hit: (-hit.score, hit.document.id))


class CrossEncoderReranker:
    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", revision: str | None = None):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model, revision=revision)

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        if not hits:
            return []
        pairs = [(query, hit.document.title + "\n" + hit.document.text) for hit in hits]
        scores = self.model.predict(pairs)
        rescored = [Hit(hit.document, float(score)) for hit, score in zip(hits, scores)]
        return sorted(rescored, key=lambda hit: (-hit.score, hit.document.id))
