"""Deterministic feature hashing and optional transformer embeddings."""

from collections import Counter
from hashlib import blake2b
from math import sqrt
from typing import Protocol

from .tokens import tokenize

DIMENSION = 384


class Embedder(Protocol):
    def encode(self, text: str) -> list[float]: ...


class HashEmbedder:
    """A reproducible lexical vector baseline. It has no learned semantics."""

    def encode(self, text: str) -> list[float]:
        words = tokenize(text)
        features = words + [f"{a} {b}" for a, b in zip(words, words[1:])]
        vector = [0.0] * DIMENSION
        for feature, count in Counter(features).items():
            digest = blake2b(feature.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            vector[value % DIMENSION] += count if value & (1 << 63) else -count
        norm = sqrt(sum(x * x for x in vector))
        return [x / norm for x in vector] if norm else vector


class SentenceEmbedder:
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2", revision: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model, revision=revision)
        if self.model.get_sentence_embedding_dimension() != DIMENSION:
            raise ValueError(f"Embedding model must produce {DIMENSION} dimensions")

    def encode(self, text: str) -> list[float]:
        return self.model.encode(text, normalize_embeddings=True).tolist()


def cosine(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Vector dimensions differ")
    denom = sqrt(sum(x * x for x in left) * sum(x * x for x in right))
    return sum(a * b for a, b in zip(left, right)) / denom if denom else 0.0
