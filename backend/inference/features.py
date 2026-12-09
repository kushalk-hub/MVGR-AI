"""Raw-text feature extraction that reuses the offline writeprints vocabulary.

``detection.text_features.extract_features_for_text`` refits the writeprints
vocabulary on whatever it is given. For a single inference document that
produces an empty / incompatible vocabulary, so the learned ``wp_*`` n-gram
features come back missing. The offline feature matrix instead used the
vocabulary fitted on the strict **train split** and persisted at
``data/processed/fingerprinting_10k/writeprints_vocabulary.json``.

This module reproduces the offline extraction for one document by:

* running the same stylometric, GLTR and watermark extractors, and
* applying the **saved** writeprints vocabulary instead of refitting it.

It never writes a vocabulary or a checkpoint into the processed data tree: the
GLTR checkpoint is redirected to a temporary file.
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from detection.dataset_loader import ID_COLUMN, TEXT_COLUMN
from detection.feature_alignment import FAMILY_PREFIXES

DEFAULT_CONFIG_NAME = "fingerprint_config_10k"
WRITEPRINTS_PREFIX = FAMILY_PREFIXES["writeprints"]


class FeatureExtractionError(RuntimeError):
    """Raw text could not be turned into the requested feature vector."""


def _ensure_script_path() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    scripts_dir = repo_root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))


def _placeholders(config: dict[str, Any]) -> dict[str, str]:
    columns = list(config["input"].get("metadata_columns", []))
    placeholders = {column: "" for column in columns}
    placeholders.update(
        {
            "label": "0",
            "source_dataset": "unknown",
            "source_task": "unknown",
            "text_type": "original",
            "graph_category": "original",
            "domain": "unknown",
            "ai_model": "unknown",
            ID_COLUMN: "inference:0",
        }
    )
    return placeholders


@lru_cache(maxsize=4)
def _load_vocabulary(config_name: str) -> tuple[dict[str, Any], Path]:
    from shared.paths import load_config, resolve

    config = load_config(config_name)
    output = config.get("outputs", {}).get(
        "writeprints_vocabulary", "data/processed/fingerprinting_10k/writeprints_vocabulary.json"
    )
    path = resolve(output)
    if not path.exists():
        raise FeatureExtractionError(f"missing writeprints vocabulary: {path}")
    return json.loads(path.read_text(encoding="utf-8")), path


@lru_cache(maxsize=4)
def _build_extractor(config_name: str) -> Any:
    from fingerprinting.writeprints import GROUPS, WriteprintsExtractor
    from shared.paths import load_config

    vocabulary, _ = _load_vocabulary(config_name)
    config = load_config(config_name)
    extractor = WriteprintsExtractor(config=config.get("writeprints", {}))
    extractor.vocab = {
        group: list(vocabulary.get("groups", {}).get(group, [])) for group in GROUPS
    }
    extractor.vocab_limits = dict(
        vocabulary.get("vocab_limits", extractor.vocab_limits)
    )
    extractor.normalization = str(
        vocabulary.get("normalization", extractor.normalization)
    )
    extractor.min_df = int(
        vocabulary.get("min_document_frequency", extractor.min_df)
    )
    extractor.function_words = tuple(
        str(word).lower()
        for word in vocabulary.get("function_words", extractor.function_words)
    )
    extractor.corpus_size = int(vocabulary.get("corpus_size", 0))
    if extractor.normalization == "tfidf":
        # The persisted vocabulary does not carry document frequencies, so a
        # tfidf transform could not be reproduced exactly. Fail loud instead of
        # silently returning wrong values.
        raise FeatureExtractionError(
            "writeprints vocabulary uses tfidf normalization but does not persist "
            "document frequencies; exact raw-text features are unavailable"
        )
    extractor._fitted = True  # noqa: SLF001 - reuse the fitted transform path
    return extractor


def writeprints_vocabulary_sha(path: Path | None = None, config_name: str = DEFAULT_CONFIG_NAME) -> str:
    import hashlib

    _, resolved = _load_vocabulary(config_name)
    target = path or resolved
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extraction_config(config_name: str) -> dict[str, Any]:
    """Load the extraction config and redirect the GLTR checkpoint to a temp dir."""

    from shared.paths import load_config

    config = copy.deepcopy(load_config(config_name))
    checkpoint = config.setdefault("gltr", {}).setdefault("checkpoint", {})
    checkpoint["enabled"] = True
    checkpoint["path"] = str(
        Path(tempfile.gettempdir()) / "mvgr_gltr_inference_checkpoint.csv"
    )
    return config


def extract_document_with_tables(
    text: str,
    config_name: str = DEFAULT_CONFIG_NAME,
) -> dict[str, Any]:
    """Run every documented extractor once and return the raw feature tables.

    The returned mapping contains the four feature tables together with the
    per-module status dictionaries emitted by the extraction pipeline. Callers
    can therefore summarise the evidence without extracting the text twice.
    """

    if not isinstance(text, str) or not text.strip():
        raise FeatureExtractionError("text is empty")

    _ensure_script_path()
    from fingerprint_pipeline import (  # type: ignore[import-not-found]
        _parse_corpus,
        run_gltr,
        run_stylometric,
        run_watermark,
    )

    config = _extraction_config(config_name)
    stylo_cfg = config.get("stylometric", {})
    corpus = _parse_corpus(
        [str(text)],
        stylo_cfg.get("spacy_model", "en_core_web_sm"),
        list(stylo_cfg.get("spacy_disable", ["ner"])),
    )
    frame = pd.DataFrame([{**_placeholders(config), TEXT_COLUMN: str(text)}])

    stylometric, stylometric_status = run_stylometric(config, frame, corpus=corpus)
    gltr, gltr_status = run_gltr(config, frame, resume=False)
    watermark, watermark_status = run_watermark(config, frame)

    extractor = _build_extractor(DEFAULT_CONFIG_NAME)
    parsed = corpus[0]
    writeprints_values = extractor.transform(
        parsed["text"], parsed["tokens"], parsed["pos_tags"]
    )
    writeprints = pd.DataFrame([{ID_COLUMN: "inference:0", **writeprints_values}])

    return {
        "config": config,
        "tables": {
            "stylometric": stylometric,
            "writeprints": writeprints,
            "gltr": gltr,
            "watermark": watermark,
        },
        "status": {
            "stylometric": stylometric_status,
            "gltr": gltr_status,
            "watermark": watermark_status,
        },
    }


def _tables_for_text(config: dict[str, Any], text: str) -> dict[str, pd.DataFrame | None]:
    """Backwards-compatible helper returning only the feature tables."""

    _ = config  # the config is reloaded identically inside extract_document_with_tables
    return extract_document_with_tables(text)["tables"]


def feature_values(
    tables: dict[str, pd.DataFrame | None], feature_names: list[str]
) -> dict[str, float]:
    values: dict[str, float] = {}
    for feature_name in feature_names:
        family = None
        for candidate, prefix in FAMILY_PREFIXES.items():
            if feature_name.startswith(prefix):
                family = candidate
                source_column = feature_name[len(prefix) :]
                break
        if family is None:
            raise FeatureExtractionError(
                f"unknown feature family for column {feature_name!r}"
            )
        table = tables.get(family)
        if table is None or table.empty or source_column not in table.columns:
            values[feature_name] = float("nan")
            continue
        raw = table[source_column].iloc[0]
        values[feature_name] = float(raw) if pd.notna(raw) else float("nan")
    return values


def extract_document_features(
    text: str,
    *,
    feature_names: list[str],
    config_name: str = DEFAULT_CONFIG_NAME,
) -> dict[str, float]:
    """Extract exactly ``feature_names`` for one document using saved artifacts."""

    tables = extract_document_with_tables(text, config_name)["tables"]
    return feature_values(tables, feature_names)


__all__ = [
    "DEFAULT_CONFIG_NAME",
    "FeatureExtractionError",
    "extract_document_features",
    "extract_document_with_tables",
    "feature_values",
    "writeprints_vocabulary_sha",
]
