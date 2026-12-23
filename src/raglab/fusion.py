"""Reciprocal rank fusion for combining ranked lists."""

from collections import defaultdict

from .domain import Hit


def reciprocal_rank_fusion(rankings: list[list[Hit]], constant: int = 60) -> list[Hit]:
    if constant < 1:
        raise ValueError("RRF constant must be positive")
    scores: dict[str, float] = defaultdict(float)
    documents = {}
    for ranking in rankings:
        seen = set()
        for rank, hit in enumerate(ranking, 1):
            key = hit.document.id
            if key in seen:
                continue
            seen.add(key)
            documents[key] = hit.document
            scores[key] += 1 / (constant + rank)
    return [Hit(documents[key], scores[key]) for key in sorted(scores, key=lambda key: (-scores[key], key))]
