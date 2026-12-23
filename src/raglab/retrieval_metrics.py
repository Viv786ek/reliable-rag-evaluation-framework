"""Ranked retrieval metrics with binary and graded relevance judgments."""

from math import log2


def retrieval_metrics(ranked_ids: list[str], relevance: dict[str, int], k: int) -> dict[str, float]:
    if k < 1 or len(set(ranked_ids)) != len(ranked_ids):
        raise ValueError("Require positive k and unique ranked IDs")
    top = ranked_ids[:k]
    relevant = set(relevance)
    found = sum(doc in relevant for doc in top)
    reciprocal_rank = next((1 / rank for rank, doc in enumerate(top, 1) if doc in relevant), 0.0)

    def dcg(grades: list[int]) -> float:
        return sum((2 ** grade - 1) / log2(rank + 1) for rank, grade in enumerate(grades, 1))

    actual = dcg([relevance.get(doc, 0) for doc in top])
    ideal = dcg(sorted(relevance.values(), reverse=True)[:k])
    return {
        "recall": found / len(relevant) if relevant else 0.0,
        "precision": found / k,
        "mrr": reciprocal_rank,
        "ndcg": actual / ideal if ideal else 0.0,
    }
