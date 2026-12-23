"""Shared tokenization for the transparent offline baselines."""

import re

_WORD = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.casefold())


def normalize(text: str) -> str:
    return " ".join(tokenize(text))
