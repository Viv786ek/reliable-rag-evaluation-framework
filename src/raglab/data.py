"""Load and validate the versioned, synthetic research corpus."""

import json
import os
from pathlib import Path

from .domain import Case, Document


def data_dir() -> Path:
    return Path(os.environ.get("RAGLAB_DATA_DIR", Path(__file__).resolve().parents[2] / "data"))


def load_dataset(directory: Path | None = None) -> tuple[list[Document], list[Case]]:
    directory = directory or data_dir()
    docs = [Document(**row) for row in json.loads((directory / "documents.json").read_text(encoding="utf-8"))]
    cases = [Case(**row) for row in json.loads((directory / "cases.json").read_text(encoding="utf-8"))]
    ids = {doc.id for doc in docs}
    if len(ids) != len(docs) or len({case.id for case in cases}) != len(cases):
        raise ValueError("Document and case IDs must be unique")
    for case in cases:
        if not set(case.relevance) <= ids or any(type(v) is not int or v < 1 for v in case.relevance.values()):
            raise ValueError(f"Invalid relevance judgments for {case.id}")
    return docs, cases
