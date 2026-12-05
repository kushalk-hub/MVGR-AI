"""Configuration loader for the isolated GNN v2 branch.

Enforces CPU-only execution and the strict leakage-safe split settings. The
v1 config is never mutated; a deep copy is loaded from the v2 YAML file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
V2_ROOT = REPO_ROOT / "mvgr-ai-gnn-v2"
DEFAULT_CONFIG = V2_ROOT / "configs" / "gnn_v2_config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else DEFAULT_CONFIG
    if not config_path.is_absolute():
        config_path = REPO_ROOT / config_path
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if str(config.get("execution", {}).get("device", "")).lower() != "cpu":
        raise ValueError("gnn_v2_config.yaml execution.device must be 'cpu'")
    split = config["split"]
    if not (split.get("link_source_rows") and split.get("link_near_duplicates")):
        raise ValueError("GNN v2 requires strict connected-component split flags")
    if float(split.get("test_fraction", 0.0)) != 0.0:
        raise ValueError("test split is locked; test_fraction must be 0")
    if config["dataset"]["sha256"] != (
        "736a7ea9da1835199a640f68788596185e00931f9496b9d3c7b39eac94257ad9"
    ):
        raise ValueError("unexpected dataset sha256 in v2 config")
    return config
