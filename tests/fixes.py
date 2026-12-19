"""Candidate code shared by the worker and gate tests."""

FULL_FIX = '''"""Small text statistics helpers."""
from __future__ import annotations

import re

_WORD = re.compile(r"[^\\W_]+(?:'[^\\W_]+)*")


def words(text: str) -> list[str]:
    """Split text into lowercase words. Punctuation is not part of a word."""
    return _WORD.findall(text.lower())


def word_count(text: str) -> int:
    return len(words(text))


def top_words(text: str, n: int = 3) -> list[tuple[str, int]]:
    """The n most common words with their counts, most common first."""
    counts: dict[str, int] = {}
    for w in words(text):
        counts[w] = counts.get(w, 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
'''
