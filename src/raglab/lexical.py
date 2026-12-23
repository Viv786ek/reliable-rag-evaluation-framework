"""An in-memory BM25 lexical baseline."""

from collections import Counter
from math import log

from .domain import Document, Hit
from .tokens import tokenize


def bm25(query: str, documents: list[Document], k1: float = 1.5, b: float = 0.75) -> list[Hit]:
    if not documents:
        return []
    terms = [Counter(tokenize(doc.title + " " + doc.text)) for doc in documents]
    lengths = [sum(counts.values()) for counts in terms]
    average = sum(lengths) / len(lengths) or 1.0
    query_terms = set(tokenize(query))
    frequencies = {term: sum(term in counts for counts in terms) for term in query_terms}
    hits = []
    for doc, counts, length in zip(documents, terms, lengths):
        score = 0.0
        for term in sorted(query_terms):
            frequency = counts[term]
            if frequency:
                df = frequencies[term]
                idf = log(1 + (len(documents) - df + 0.5) / (df + 0.5))
                score += idf * frequency * (k1 + 1) / (frequency + k1 * (1 - b + b * length / average))
        if score > 0:
            hits.append(Hit(doc, score))
    return sorted(hits, key=lambda hit: (-hit.score, hit.document.id))
