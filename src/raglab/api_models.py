"""Validated API request models."""

from typing import Literal

from pydantic import BaseModel, Field


class DocumentInput(BaseModel):
    id: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1, max_length=500)
    text: str = Field(min_length=1, max_length=100000)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    mode: Literal["lexical", "dense", "hybrid"] = "hybrid"
    k: int = Field(default=5, ge=1, le=50)
    candidates: int = Field(default=20, ge=1, le=200)
    rerank: bool = False


class EvaluationRequest(BaseModel):
    answer: str = Field(max_length=20000)
    contexts: list[DocumentInput] = Field(default_factory=list, max_length=200)
    reference: str | None = Field(default=None, max_length=20000)
    ranked_ids: list[str] | None = None
    relevance: dict[str, int] | None = None
    k: int = Field(default=5, ge=1, le=200)


class FeedbackRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    answer: str = Field(max_length=20000)
    rating: int = Field(ge=1, le=5)
    notes: str = Field(default="", max_length=4000)
