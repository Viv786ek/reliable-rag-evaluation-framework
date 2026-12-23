"""Shared immutable research records."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Hit:
    document: Document
    score: float


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    relevance: dict[str, int] = field(default_factory=dict)
    reference: str = ""
