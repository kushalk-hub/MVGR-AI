"""Build verified lexical and syntactic JSONL graph exports for a dataset.

The builders receive a frame containing ONLY ``sample_id`` and ``text``, so
labels, family, source, task, text_type and split cannot leak into a graph
artifact. Generation delegates to the repository's existing
``graph_engine.graph_builder.build_graph``; serialization uses the existing
``write_view_export``.

Why a local copy of ``build_view_export``? The teammate's ``build_view_export``
hard-codes ``validate=True``, which runs ``jsonschema`` Draft202012 validation
per record and re-reads the schema from disk every time. At 10k samples this
dominates runtime. We call ``write_view_export(validate=False)`` here and run
equivalent structural checks over the written export in
``graph_construction.validation`` (no teammate file is modified).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

import pandas as pd
import yaml

from graph_engine.graph_builder import build_graph
from graph_engine.graph_export.export import write_view_export
from shared.contracts.ids import config_id as make_config_id
from shared.contracts.ids import graph_build_id as make_graph_build_id
from shared.contracts.validators import write_json


def load_graph_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _build_one_view(
    *,
    graph_frame: pd.DataFrame,
    view: str,
    graph_cfg: dict[str, Any],
    output_root: Path,
    dataset_version: str,
    split_id: str,
    source_description: str,
) -> dict[str, Any]:
    spec_version = str(graph_cfg["graph_spec_version"])
    view_config = dict(graph_cfg["views"][view])
    view_config["shared_max_nodes"] = int(graph_cfg["shared"]["max_nodes"])
    cfg_id = make_config_id(
        {
            "graph_spec_version": spec_version,
            "view": view,
            "view_config": view_config,
            "tokenizer": graph_cfg["shared"]["tokenizer_version"],
        }
    )
    allowed = graph_frame.iloc[:, 0].astype(str).tolist()
    build_id = make_graph_build_id(
        dataset_version=dataset_version,
        split_id_value=split_id,
        graph_spec_version=spec_version,
        config=view_config,
        sample_ids=sorted(allowed),
    )
    output_dir = output_root / build_id
    failures: list[dict[str, str]] = []

    def records() -> Iterator[dict[str, Any]]:
        for row in graph_frame.itertuples(index=False):
            try:
                yield build_graph(
                    view,
                    sample_id=str(row[0]),
                    text=str(row[1]),
                    graph_build_id=build_id,
                    config_id=cfg_id,
                    view_config=view_config,
                    graph_spec_version=spec_version,
                )
            except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
                failures.append({"sample_id": str(row[0]), "reason": repr(exc)})
                if view == "syntactic" and "ParserUnavailable" in type(exc).__name__:
                    raise
                if len(failures) >= 50:
                    raise RuntimeError(
                        f"aborting graph build after {len(failures)} failures; first={failures[0]}"
                    ) from exc

    manifest = write_view_export(
        records(),
        output_dir=output_dir,
        build_meta={
            "graph_build_id": build_id,
            "graph_view": view,
            "graph_spec_version": spec_version,
            "config_id": cfg_id,
            "dataset_version": dataset_version,
            "split_id": split_id,
            "tokenizer_version": graph_cfg["shared"]["tokenizer_version"],
            "config": view_config,
            "source_description": source_description,
            "target_metadata_in_export": False,
        },
        validate=False,
    )
    if failures:
        write_json(output_dir / f"{view}.failures.json", failures)
    manifest["failures"] = len(failures)
    return manifest


def build_graph_exports(
    *,
    config: dict[str, Any],
    frame: pd.DataFrame,
    views: list[str] | None = None,
) -> dict[str, Any]:
    """Build one canonical JSONL export per requested view for all frame rows."""
    graph_cfg = load_graph_config(config["graph"]["graph_config_path"])
    views = views or list(config["graph"]["views"])
    id_col = config["dataset"]["id_column"]
    text_col = config["dataset"]["text_column"]

    graph_frame = frame[[id_col, text_col]].copy()
    graph_frame[id_col] = graph_frame[id_col].astype(str)
    graph_frame[text_col] = graph_frame[text_col].fillna("").astype(str)
    sample_ids = graph_frame[id_col].tolist()

    dataset_sha = config["dataset"]["sha256"]
    if not dataset_sha:
        raise ValueError("dataset sha256 is required in gnn_config.yaml")
    pipeline_build_id = "gb_" + hashlib.sha256(
        json.dumps(
            {
                "dataset_sha256": dataset_sha,
                "graph_spec_version": graph_cfg["graph_spec_version"],
                "views": sorted(views),
                "tokenizer": graph_cfg["shared"]["tokenizer_version"],
                "n_samples": len(sample_ids),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:24]

    output_root = Path(config["graph"]["output_root"])
    manifests: dict[str, Any] = {}
    for view in views:
        if view not in graph_cfg["views"]:
            raise ValueError(f"unknown graph view {view!r}")
        manifests[view] = _build_one_view(
            graph_frame=graph_frame,
            view=view,
            graph_cfg=graph_cfg,
            output_root=output_root,
            dataset_version=dataset_sha[:16],
            split_id=f"gnn_{pipeline_build_id}",
            source_description=(
                "CPU GNN branch: all eligible rows of 10000.csv, "
                "sample_id/text only, no target metadata."
            ),
        )

    report = {
        "pipeline_build_id": pipeline_build_id,
        "dataset_sha256": dataset_sha,
        "graph_spec_version": graph_cfg["graph_spec_version"],
        "tokenizer_version": graph_cfg["shared"]["tokenizer_version"],
        "spacy_model": config["graph"]["spacy_model"],
        "n_samples": len(sample_ids),
        "views": views,
        "manifests": manifests,
    }
    report_path = Path(config["graph"]["build_report"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report
