"""Evidence summaries built from the feature tables already extracted per request.

The deterministic branch extracts stylometric, Writeprints, GLTR and watermark
feature tables from the raw text. This module only *summarises* those tables for
the UI; it never re-extracts, never invents values and never turns a feature
into a claim about authorship.

Two distinct concepts are kept apart on purpose:

* **Fingerprint features** describe the style of the text. No reference index is
  configured for the online pipeline, so no similarity/match is computed.
* **Watermark feature extraction** is not watermark detection. Detection is only
  meaningful for the specific scheme and key configured; the absence of a
  detection is never evidence of human authorship.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from shared.preprocessing.text import (
    normalize_text,
    sha256_text,
    split_sentences,
    word_count,
)

FINGERPRINT_LIMITATIONS = (
    "SHA-256 is an exact hash of the input text; it is not author identification.",
    "Stylometric values are statistical writing characteristics. Similarity is "
    "not proof of common authorship.",
    "Writeprints are function-word and writing-pattern features, not a stored "
    "author profile.",
    "GLTR values are language-model token statistics, not an authorship verdict.",
    "Reference matching is unavailable without a configured train-only reference "
    "fingerprint index.",
    "Simulated or demo records carry no stored evidence and are reported as "
    "unavailable rather than filled with example values.",
)

WATERMARK_NOTE = (
    "Watermark verification is only meaningful for a specific scheme and key. "
    "A not-detected result concerns the tested scheme only and is never evidence "
    "of human authorship."
)

STYLOMETRIC_DESCRIPTION = "Statistical writing characteristics."
WRITEPRINTS_DESCRIPTION = "Function-word and writing-pattern features."
GLTR_DESCRIPTION = "Language-model token statistics."
SHA256_NOTE = "Exact SHA-256 text hash; it identifies this input text, not its author."

# Curated, human-readable subset of the real extractor output. Every value is
# read from the table the model itself consumed; nothing is derived here.
STYLOMETRIC_FEATURES: tuple[tuple[str, str], ...] = (
    ("vocab_total_words", "Total words"),
    ("vocab_unique_words", "Unique words"),
    ("vocab_type_token_ratio", "Type-token ratio"),
    ("vocab_hapax_ratio", "Hapax ratio"),
    ("vocab_avg_word_length", "Mean word length"),
    ("vocab_stopword_ratio", "Stopword ratio"),
    ("sent_count", "Sentence count"),
    ("sent_avg_length", "Mean sentence length"),
    ("sent_length_std", "Sentence length std. dev."),
    ("pos_noun_ratio", "Noun ratio"),
    ("pos_verb_ratio", "Verb ratio"),
    ("pos_adjective_ratio", "Adjective ratio"),
    ("pos_pronoun_ratio", "Pronoun ratio"),
    ("syn_dependency_diversity", "Dependency diversity"),
    ("syn_distance_mean", "Mean dependency distance"),
    ("syn_tree_depth", "Mean tree depth"),
    ("read_flesch_reading_ease", "Flesch reading ease"),
    ("read_flesch_kincaid_grade", "Flesch-Kincaid grade"),
    ("punct_density", "Punctuation density"),
)

WRITEPRINTS_FEATURES: tuple[tuple[str, str], ...] = (
    ("wp_summary_ttr", "Writeprints type-token ratio"),
    ("wp_summary_mean_word_length", "Writeprints mean word length"),
    ("wp_summary_word_length_std", "Writeprints word-length std. dev."),
    ("wp_summary_char_entropy", "Writeprints character entropy"),
    ("wp_fw_the", "Function word: the"),
    ("wp_fw_and", "Function word: and"),
    ("wp_fw_of", "Function word: of"),
    ("wp_fw_to", "Function word: to"),
    ("wp_fw_in", "Function word: in"),
)

GLTR_FEATURES: tuple[tuple[str, str], ...] = (
    ("gltr_token_count", "Scored tokens"),
    ("gltr_mean_prob", "Mean token probability"),
    ("gltr_perplexity", "Perplexity"),
    ("gltr_mean_rank", "Mean token rank"),
    ("gltr_frac_rank_le_10", "Fraction rank <= 10"),
    ("gltr_frac_rank_le_100", "Fraction rank <= 100"),
    ("gltr_frac_rank_le_1000", "Fraction rank <= 1000"),
    ("gltr_entropy_mean", "Mean next-token entropy"),
)

WATERMARK_FEATURES: tuple[tuple[str, str], ...] = (
    ("watermark_watermarked_token_count", "Tokens tested"),
    ("watermark_green_count", "Green-list tokens"),
    ("watermark_green_proportion", "Green-list proportion"),
    ("watermark_expected_proportion", "Expected proportion under null"),
    ("watermark_z_score", "Green-list z-score"),
    ("watermark_p_value", "Exact one-sided p-value"),
)


def _number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _first(table: pd.DataFrame | None, column: str) -> Any:
    if table is None or table.empty or column not in table.columns:
        return None
    value = table[column].iloc[0]
    return None if pd.isna(value) else value


def _features(
    table: pd.DataFrame | None,
    columns: tuple[tuple[str, str], ...],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if table is None or table.empty:
        return items
    for name, label in columns:
        if name not in table.columns:
            continue
        items.append({"name": name, "label": label, "value": _number(_first(table, name))})
    return items


def _gltr_group(
    table: pd.DataFrame | None, status: dict[str, Any] | None
) -> dict[str, Any]:
    status = status or {}
    token_count = _number(_first(table, "gltr_token_count"))
    if status.get("available") is False:
        return {
            "name": "GLTR token statistics",
            "description": GLTR_DESCRIPTION,
            "status": "unavailable",
            "reason": str(status.get("reason") or "The GLTR local model is unavailable."),
            "features": [],
        }
    if token_count is None or token_count <= 0:
        return {
            "name": "GLTR token statistics",
            "description": GLTR_DESCRIPTION,
            "status": "unavailable",
            "reason": "GLTR produced no token statistics for this text.",
            "features": [],
        }
    return {
        "name": "GLTR token statistics",
        "description": GLTR_DESCRIPTION,
        "status": "available",
        "reason": "",
        "features": _features(table, GLTR_FEATURES),
    }


def _watermark_evidence(
    table: pd.DataFrame | None,
    status: dict[str, Any] | None,
) -> dict[str, Any]:
    status = status or {}
    provider = str(_first(table, "watermark_provider") or "unigram_greenlist")
    table_available = table is not None and not table.empty
    key_configured = bool(status.get("key_configured", False))
    thresholds = status.get("thresholds")
    if not isinstance(thresholds, dict):
        thresholds = {}

    if table_available:
        extraction_status = "available"
        extraction_reason = ""
        detection_status = str(_first(table, "watermark_status") or "unsupported")
        detected_raw = _first(table, "watermark_detected")
        detected = None if detected_raw is None else bool(detected_raw)
        confidence = _number(_first(table, "watermark_confidence"))
        details = str(_first(table, "watermark_details") or "")
        features = _features(table, WATERMARK_FEATURES)
    else:
        # Feature extraction failed or produced no table. This is not a negative
        # watermark verdict: report the extraction as unavailable and never turn
        # the absence of a table into "no watermark" or "human authorship".
        extraction_status = "unavailable"
        extraction_reason = (
            "Watermark feature extraction produced no table for this text. No "
            "detection verdict can be derived without extracted statistics."
        )
        detection_status = "unavailable"
        detected = None
        confidence = None
        details = extraction_reason
        features = []

    return {
        "feature_extraction": {
            "status": extraction_status,
            "provider": provider,
            "reason": extraction_reason,
            "features": features,
        },
        "detection": {
            "status": detection_status,
            "provider": provider,
            "detected": detected,
            "confidence": confidence,
            "key_configured": key_configured,
            "details": details,
            "note": WATERMARK_NOTE,
        },
        # Public scheme/threshold metadata only. The secret key is never included.
        "thresholds": {
            str(key): value
            for key, value in thresholds.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        },
    }


def summarize_evidence(text: str, bundle: dict[str, Any]) -> dict[str, Any]:
    """Summarise an ``extract_document_with_tables`` bundle for the API."""

    tables = bundle.get("tables", {})
    status = bundle.get("status", {})
    normalized = normalize_text(str(text))

    stylometric_table = tables.get("stylometric")
    writeprints_table = tables.get("writeprints")
    stylometric_features = _features(stylometric_table, STYLOMETRIC_FEATURES)
    writeprints_features = _features(writeprints_table, WRITEPRINTS_FEATURES)

    groups = [
        {
            "name": "Stylometric",
            "description": STYLOMETRIC_DESCRIPTION,
            "status": "available" if stylometric_features else "unavailable",
            "reason": "" if stylometric_features else "Stylometric extraction returned no features.",
            "features": stylometric_features,
        },
        {
            "name": "Writeprints",
            "description": WRITEPRINTS_DESCRIPTION,
            "status": "available" if writeprints_features else "unavailable",
            "reason": "" if writeprints_features else "The saved Writeprints vocabulary produced no features.",
            "features": writeprints_features,
        },
        _gltr_group(tables.get("gltr"), status.get("gltr")),
    ]

    fingerprint_status = "available" if all(
        group["status"] == "available" for group in groups
    ) else "partial"

    return {
        "fingerprint": {
            "status": fingerprint_status,
            "sha256": sha256_text(str(text)),
            "sha256_note": SHA256_NOTE,
            "hash_algorithm": "SHA-256",
            "characters": len(str(text)),
            "words": word_count(str(text)),
            "sentences": len(split_sentences(normalized)),
            "groups": groups,
            "reference_index": {
                "label": "Reference matching",
                "status": "unavailable",
                "reason": (
                    "Reference matching is unavailable: no train-only reference "
                    "fingerprint index is configured, so no reference similarity or "
                    "top match is computed."
                ),
            },
        },
        "watermark": _watermark_evidence(
            tables.get("watermark"), status.get("watermark")
        ),
        "limitations": list(FINGERPRINT_LIMITATIONS),
    }


__all__ = [
    "FINGERPRINT_LIMITATIONS",
    "GLTR_DESCRIPTION",
    "SHA256_NOTE",
    "STYLOMETRIC_DESCRIPTION",
    "WATERMARK_NOTE",
    "WRITEPRINTS_DESCRIPTION",
    "summarize_evidence",
]
