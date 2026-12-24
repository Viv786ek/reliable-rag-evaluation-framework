"""Transparent, conservative answer evaluation proxies."""

from collections import Counter
import re

from .domain import Document
from .tokens import normalize, tokenize


def split_claims(answer: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", answer.strip()) if normalize(part)]


def groundedness(answer: str, contexts: list[Document]) -> dict[str, float | int | None]:
    """Measure exact normalized claim containment. Unsupported is not necessarily false."""
    claims = split_claims(answer)
    texts = [normalize(doc.text) for doc in contexts]
    supported = sum(any(f" {normalize(claim)} " in f" {text} " for text in texts) for claim in claims)
    unsupported_rate = 1 - supported / len(claims) if claims else None
    return {
        "claims": len(claims),
        "supported_claims": supported,
        "groundedness": supported / len(claims) if claims else None,
        "unsupported_rate": unsupported_rate,
        "hallucination_proxy": unsupported_rate,
    }


def answer_relevance(answer: str, reference: str) -> float:
    """Token F1 against a reference answer, a lexical proxy for relevance."""
    predicted, expected = Counter(tokenize(answer)), Counter(tokenize(reference))
    overlap = sum((predicted & expected).values())
    if not predicted or not expected or not overlap:
        return 0.0
    precision = overlap / sum(predicted.values())
    recall = overlap / sum(expected.values())
    return 2 * precision * recall / (precision + recall)
