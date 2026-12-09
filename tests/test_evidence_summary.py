"""Tests for the fingerprint/watermark evidence summary.

The summary is a pure transformation over the feature tables the deterministic
branch already extracted. These tests feed synthetic tables so no model is
loaded and no feature extraction is performed.
"""

from __future__ import annotations

import hashlib

import pandas as pd

from backend.inference.evidence import summarize_evidence
from shared.preprocessing.text import normalize_text, sha256_text, split_sentences, word_count

TEXT = "This is a short example. It contains two sentences for checking."


def _bundle(*, gltr_available: bool = False, key_configured: bool = False):
    watermark_columns = {
        "watermark_status": "detected" if key_configured else "unsupported",
        "watermark_provider": "unigram_greenlist",
        "watermark_detected": True if key_configured else None,
        "watermark_confidence": 0.99 if key_configured else None,
        "watermark_watermarked_token_count": 8 if key_configured else None,
        "watermark_green_count": 6 if key_configured else None,
        "watermark_green_proportion": 0.75 if key_configured else None,
        "watermark_expected_proportion": 0.25 if key_configured else None,
        "watermark_z_score": 5.1 if key_configured else None,
        "watermark_p_value": 1e-6 if key_configured else None,
        "watermark_details": "green-list bias" if key_configured else "No key configured.",
    }
    gltr_columns = {
        "gltr_token_count": 12 if gltr_available else None,
        "gltr_mean_prob": 0.4 if gltr_available else None,
        "gltr_perplexity": 55.0 if gltr_available else None,
        "gltr_mean_rank": 120.0 if gltr_available else None,
        "gltr_frac_rank_le_10": 0.2 if gltr_available else None,
        "gltr_frac_rank_le_100": 0.5 if gltr_available else None,
        "gltr_frac_rank_le_1000": 0.8 if gltr_available else None,
        "gltr_entropy_mean": 2.3 if gltr_available else None,
    }
    return {
        "tables": {
            "stylometric": pd.DataFrame(
                [
                    {
                        "vocab_total_words": 9.0,
                        "vocab_type_token_ratio": 0.8,
                        "sent_count": 2.0,
                        "read_flesch_reading_ease": 70.1,
                    }
                ]
            ),
            "writeprints": pd.DataFrame(
                [{"wp_summary_ttr": 0.7, "wp_fw_the": 2.0}]
            ),
            "gltr": pd.DataFrame([gltr_columns]),
            "watermark": pd.DataFrame([watermark_columns]),
        },
        "status": {
            "gltr": (
                {"available": True, "execution_status": "ok"}
                if gltr_available
                else {"available": False, "reason": "local model not installed"}
            ),
            "watermark": {"key_configured": key_configured},
        },
    }


def test_fingerprint_uses_exact_sha256_and_real_feature_values() -> None:
    evidence = summarize_evidence(TEXT, _bundle())
    fingerprint = evidence["fingerprint"]

    assert fingerprint["sha256"] == hashlib.sha256(TEXT.encode("utf-8")).hexdigest()
    assert fingerprint["characters"] == len(TEXT)
    assert fingerprint["words"] == word_count(TEXT)
    assert fingerprint["sentences"] == len(split_sentences(normalize_text(TEXT)))

    groups = {group["name"]: group for group in fingerprint["groups"]}
    stylometric = {f["name"]: f["value"] for f in groups["Stylometric"]["features"]}
    assert stylometric["vocab_total_words"] == 9.0
    assert stylometric["read_flesch_reading_ease"] == 70.1

    writeprints = {f["name"]: f["value"] for f in groups["Writeprints"]["features"]}
    assert writeprints["wp_summary_ttr"] == 0.7


def test_reference_index_is_reported_unavailable_not_fabricated() -> None:
    reference = summarize_evidence(TEXT, _bundle())["fingerprint"]["reference_index"]
    assert reference["status"] == "unavailable"
    assert "no train-only reference" in reference["reason"].lower()
    assert "similarity" in reference["reason"].lower()


def test_unavailable_gltr_is_explained_without_values() -> None:
    fingerprint = summarize_evidence(TEXT, _bundle(gltr_available=False))["fingerprint"]
    group = next(g for g in fingerprint["groups"] if g["name"].startswith("GLTR"))
    assert group["status"] == "unavailable"
    assert group["reason"] == "local model not installed"
    assert group["features"] == []
    assert fingerprint["status"] == "partial"


def test_available_gltr_reports_real_token_statistics() -> None:
    fingerprint = summarize_evidence(TEXT, _bundle(gltr_available=True))["fingerprint"]
    group = next(g for g in fingerprint["groups"] if g["name"].startswith("GLTR"))
    assert group["status"] == "available"
    values = {f["name"]: f["value"] for f in group["features"]}
    assert values["gltr_token_count"] == 12.0
    assert values["gltr_perplexity"] == 55.0
    assert fingerprint["status"] == "available"


def test_watermark_default_is_feature_extraction_not_detection() -> None:
    evidence = summarize_evidence(TEXT, _bundle())
    watermark = evidence["watermark"]

    assert watermark["feature_extraction"]["status"] == "available"
    assert all(feature["value"] is None for feature in watermark["feature_extraction"]["features"])

    detection = watermark["detection"]
    assert detection["status"] == "unsupported"
    assert detection["detected"] is None
    assert detection["confidence"] is None
    assert detection["key_configured"] is False
    assert "human authorship" in detection["note"].lower()


def test_watermark_detection_preserves_computed_values_only_when_configured() -> None:
    detection = summarize_evidence(TEXT, _bundle(key_configured=True))["watermark"]["detection"]
    assert detection["status"] == "detected"
    assert detection["detected"] is True
    assert detection["confidence"] == 0.99
    assert detection["key_configured"] is True

    features = {
        feature["name"]: feature["value"]
        for feature in summarize_evidence(TEXT, _bundle(key_configured=True))["watermark"][
            "feature_extraction"
        ]["features"]
    }
    assert features["watermark_green_count"] == 6.0
    assert features["watermark_z_score"] == 5.1


def _bundle_with_thresholds() -> dict:
    bundle = _bundle()
    bundle["status"]["watermark"]["thresholds"] = {
        "gamma": 0.25,
        "window": 1,
        "hash_seed": 0,
        "z_threshold": 4.0,
        "p_value_threshold": 1e-05,
        "min_tokens": 20,
    }
    return bundle


def test_watermark_thresholds_are_surfaced_and_key_never_leaked() -> None:
    evidence = summarize_evidence(TEXT, _bundle_with_thresholds())
    watermark = evidence["watermark"]

    thresholds = watermark.get("thresholds") or {}
    assert thresholds.get("z_threshold") == 4.0
    assert thresholds.get("gamma") == 0.25
    assert thresholds.get("min_tokens") == 20

    serialized = str(
        {k: v for k, v in watermark.items() if k != "thresholds"}
    ) + str(watermark["thresholds"])
    assert "MVGR_WATERMARK_KEY" not in serialized
    assert "MVGR_WATERMARK_KEY" not in str(evidence)


def test_missing_watermark_table_reports_unavailable_not_no_watermark() -> None:
    bundle = _bundle()
    bundle["tables"]["watermark"] = None
    bundle["status"]["watermark"] = {"key_configured": False}

    evidence = summarize_evidence(TEXT, bundle)
    watermark = evidence["watermark"]

    assert watermark["feature_extraction"]["status"] == "unavailable"
    assert watermark["feature_extraction"]["reason"]
    assert watermark["detection"]["status"] == "unavailable"
    assert watermark["detection"]["detected"] is None
    assert watermark["detection"]["key_configured"] is False


def test_fingerprint_terminology_descriptions_are_present() -> None:
    fingerprint = summarize_evidence(TEXT, _bundle())["fingerprint"]
    groups = {group["name"]: group for group in fingerprint["groups"]}

    assert groups["Stylometric"]["description"] == "Statistical writing characteristics."
    assert groups["Writeprints"]["description"] == (
        "Function-word and writing-pattern features."
    )
    assert groups["GLTR token statistics"]["description"] == "Language-model token statistics."
    assert fingerprint["sha256_note"]
    assert fingerprint["hash_algorithm"] == "SHA-256"


def test_sha256_is_stable_for_identical_text_and_changes_for_other_text() -> None:
    assert sha256_text(TEXT) == sha256_text(TEXT)
    assert sha256_text(TEXT) == hashlib.sha256(TEXT.encode("utf-8")).hexdigest()
    assert sha256_text(TEXT) != sha256_text(f"{TEXT} changed")


def test_empty_text_keeps_exact_hash_and_zero_counts() -> None:
    evidence = summarize_evidence("", _bundle())
    fingerprint = evidence["fingerprint"]
    assert fingerprint["sha256"] == hashlib.sha256(b"").hexdigest()
    assert fingerprint["words"] == 0
    assert fingerprint["sentences"] == 0
