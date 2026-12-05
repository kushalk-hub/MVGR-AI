"""Graph validation and coverage checks for the GNN build.

Every check is fail-loud: failures are counted and reported with reasons, never
silently dropped. Labels/metadata are checked to be absent from graph records.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from graph_engine.graph_export.export import read_export

PROTECTED_KEYS = {
    "label", "source_dataset", "source_task", "text_type", "paraphrase_status",
    "domain", "ai_model", "family_id", "group_id", "split", "padben_split",
    "graph_category", "source_row_id", "text",
}

REQUIRED_KEYS = {
    "sample_id", "graph_view", "graph_spec_version", "graph_build_id",
    "config_id", "nodes", "edges", "empty",
}


def fast_validate_record(record: dict[str, Any], view: str) -> None:
    """Structural checks equivalent to ``validate_graph_record`` but O(nodes+edges).

    jsonschema reloads the contract from disk for every call; at 10k samples
    that dominates runtime. These checks enforce the same invariants that
    matter for model input and metadata privacy.
    """
    missing = REQUIRED_KEYS - set(record)
    if missing:
        raise ValueError(f"missing keys {sorted(missing)}")
    if PROTECTED_KEYS & set(record):
        raise ValueError(f"protected metadata leak: {sorted(PROTECTED_KEYS & set(record))}")
    if record["graph_view"] != view:
        raise ValueError(f"expected view {view!r}, got {record['graph_view']!r}")
    nodes, edges = record["nodes"], record["edges"]
    if [node["node_id"] for node in nodes] != list(range(len(nodes))):
        raise ValueError("node_id values must be 0..N-1 in array order")
    if record["empty"] and (nodes or edges):
        raise ValueError("empty=true requires zero nodes and zero edges")
    if not record["empty"] and not nodes:
        raise ValueError("empty=false requires at least one node")
    expected_type = "dependency" if view == "syntactic" else "cooccurrence"
    expected_directed = view == "syntactic"
    n = len(nodes)
    for edge in edges:
        if not (0 <= edge["source"] < n and 0 <= edge["target"] < n):
            raise ValueError("edge references unknown node")
        if edge["edge_type"] != expected_type:
            raise ValueError(f"unexpected edge_type {edge['edge_type']!r}")
        if bool(edge["directed"]) != expected_directed:
            raise ValueError(f"unexpected direction for {view}")
        if float(edge["weight"]) < 0:
            raise ValueError("negative edge weight")


def validate_view_export(
    path: str | Path,
    *,
    view: str,
    expected_ids: Iterable[str],
) -> dict[str, Any]:
    path = Path(path)
    expected = set(str(value) for value in expected_ids)
    seen: set[str] = set()
    duplicates: list[str] = []
    failures: list[dict[str, str]] = []
    empty = truncated = nodes = edges = 0
    wrong_direction = 0
    leaked = 0

    for record in read_export(path):
        sample_id = str(record["sample_id"])
        if sample_id in seen:
            duplicates.append(sample_id)
        seen.add(sample_id)
        try:
            fast_validate_record(record, view)
        except Exception as exc:  # noqa: BLE001 - report, do not swallow
            failures.append({"sample_id": sample_id, "reason": repr(exc)})
            continue
        leaked += int(bool(PROTECTED_KEYS & set(record)))
        empty += int(bool(record["empty"]))
        truncated += int(bool(record.get("truncated", False)))
        nodes += len(record["nodes"])
        edges += len(record["edges"])
        for edge in record["edges"]:
            should_be_directed = view == "syntactic"
            if bool(edge["directed"]) != should_be_directed:
                wrong_direction += 1
                break

    missing = sorted(expected - seen)
    extra = sorted(seen - expected)
    ok = not (duplicates or failures or missing or extra or leaked or wrong_direction)
    return {
        "view": view,
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "expected_samples": len(expected),
        "records": len(seen),
        "empty_graphs": empty,
        "truncated_graphs": truncated,
        "nodes": nodes,
        "edges": edges,
        "duplicate_sample_ids": duplicates[:20],
        "missing_sample_ids": missing[:20],
        "extra_sample_ids": extra[:20],
        "contract_failures": failures[:20],
        "protected_metadata_leaks": leaked,
        "wrong_direction_records": wrong_direction,
        "ok": ok,
    }


def validate_build(
    config: dict[str, Any], report: dict[str, Any], expected_ids: Iterable[str]
) -> dict[str, Any]:
    output_root = Path(config["graph"]["output_root"])
    results = {}
    for view, manifest in report["manifests"].items():
        jsonl = output_root / manifest["graph_build_id"] / f"{view}.jsonl"
        results[view] = validate_view_export(jsonl, view=view, expected_ids=expected_ids)
    overall_ok = all(item["ok"] for item in results.values())
    return {
        "pipeline_build_id": report["pipeline_build_id"],
        "overall_ok": overall_ok,
        "views": results,
    }


def write_validation_report(report: dict[str, Any], config: dict[str, Any]) -> Path:
    path = Path(config["output"]["root"]) / "graph_validation_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
