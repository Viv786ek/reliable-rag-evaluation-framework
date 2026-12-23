"""A deterministic extractive answerer for reproducible demonstrations."""

from dataclasses import dataclass

from .answer_metrics import split_claims
from .domain import Hit
from .tokens import tokenize


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[str]


def extract_answer(question: str, hits: list[Hit]) -> Answer:
    terms = set(tokenize(question))
    options = []
    for rank, hit in enumerate(hits):
        for index, sentence in enumerate(split_claims(hit.document.text)):
            overlap = len(terms & set(tokenize(sentence)))
            options.append((overlap, -rank, -index, sentence, hit.document.id))
    if not options or max(options)[0] == 0:
        return Answer("", [])
    _, _, _, sentence, doc_id = max(options)
    return Answer(sentence, [doc_id])
