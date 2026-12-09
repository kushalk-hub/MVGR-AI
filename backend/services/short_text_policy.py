"""Disabled-by-default experimental short-text abstention policy."""

from __future__ import annotations

import os
import re


def _enabled() -> bool:
    return os.environ.get("MVGR_TASK2_INSUFFICIENT_EVIDENCE_ENABLED", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def minimum_supported_words() -> int:
    """Read the Task 2 candidate boundary, falling back to the investigated 16."""
    try:
        return max(1, int(os.environ.get("MVGR_TASK2_MINIMUM_SUPPORTED_WORDS", "16")))
    except ValueError:
        return 16


def whitespace_word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def short_text_insufficient_evidence(text: str, task: str) -> dict | None:
    """Return an abstention payload for enabled Task 2 inputs below the cutoff."""
    if task != "task2" or not _enabled():
        return None
    minimum = minimum_supported_words()
    count = whitespace_word_count(text)
    if count >= minimum:
        return None
    return {
        "status": "insufficient_evidence",
        "label": None,
        "predicted_class": None,
        "probabilities": None,
        "probability": None,
        "family_probabilities": None,
        "reason": "text_too_short",
        "word_count": count,
        "minimum_supported_words": minimum,
        "timing_ms": None,
        "graphs": None,
        "graph_reason": None,
    }


__all__ = [
    "minimum_supported_words",
    "short_text_insufficient_evidence",
    "whitespace_word_count",
]
