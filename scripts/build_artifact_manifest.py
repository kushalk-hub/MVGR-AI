#!/usr/bin/env python
"""Phase 1: record SHA-256 of every protected real-inference artifact.

Read-only with respect to the artifacts themselves. The manifest is written to
``reports/frontend_integration/artifact_manifest.json`` and the new deterministic
deployment directory tree is created empty, ready for the authorized refit.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.inference.artifacts import (  # noqa: E402
    DETERMINISTIC_DEPLOYMENT,
    ensure_deployment_dirs,
    sha256_file,
    verify_dataset,
    write_manifest,
)


def main() -> int:
    dataset_sha = verify_dataset()
    print(f"dataset sha256: {dataset_sha} (verified)")
    ensure_deployment_dirs()
    print(f"deployment dir: {DETERMINISTIC_DEPLOYMENT}")
    target = write_manifest()
    print(f"manifest written: {target}")

    import json

    manifest = json.loads(target.read_text(encoding="utf-8"))
    print(f"files hashed: {manifest['file_count']}")
    print(f"combined sha256: {manifest['combined_sha256']}")
    for group, items in manifest["groups"].items():
        print(f"  {group}: {len(items)} file(s)")
    # Sanity: the incompatible shipped model is present but never used.
    shipped = manifest["groups"]["shipped_deterministic_incompatible"]
    print(f"shipped deterministic (incompatible, unused): {len(shipped)} file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
