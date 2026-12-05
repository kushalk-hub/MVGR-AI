"""End-to-end verification of the real online inference pipeline.

For every finalized task this script:

1. loads the finalized (selected) fusion row from
   ``reports/fusion/generated/metrics/fusion_final_validation.json``,
2. takes a bounded sample of the untouched outer-validation rows,
3. runs the real online pipeline (deterministic + GNN v1/v2 raw-text adapters ->
   finalized fusion) on each text,
4. compares the fused probability and the predicted label against the saved
   ``fusion_*_outer.jsonl`` validation predictions.

Exit code 0 means every compared sample reproduced the finalized fusion exactly
within floating-point noise; exit code 1 means a mismatch.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import pandas as pd  # noqa: E402

from backend.inference.artifacts import PREDICTIONS  # noqa: E402
from backend.inference.fusion import fuse  # noqa: E402
from backend.inference.pipeline import RealInferencePipeline  # noqa: E402
from backend.services.tasks import TASK_ORDER, task_spec  # noqa: E402

SAMPLE_BUDGET = 8  # bounded number of untouched validation rows per task


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main() -> int:
    final = json.loads(
        (REPO / "reports" / "fusion" / "generated" / "metrics" / "fusion_final_validation.json").read_text(
            encoding="utf-8"
        )
    )

    frame = pd.read_csv(REPO / "10000.csv", usecols=["sample_id", "text"])
    frame["sample_id"] = frame["sample_id"].astype(str)
    frame["text"] = frame["text"].astype(str)
    text_by_id = dict(zip(frame["sample_id"], frame["text"]))

    pipeline = RealInferencePipeline()
    failures: list[str] = []
    checked = 0
    for task in TASK_ORDER:
        selected = final[task]["selected_by_oof"]
        candidate = str(selected["candidate"])
        rule = str(selected["rule"])
        threshold = float(selected["oof_threshold"])
        row = next(
            item
            for item in final[task]["rows"]
            if str(item["candidate"]) == candidate and str(item["rule"]) == rule
        )
        saved_path = REPO / str(row["validation_probabilities"])
        saved_rows = _read_jsonl(saved_path)
        samples = saved_rows[:SAMPLE_BUDGET]
        for saved in samples:
            sample_id = str(saved["sample_id"])
            text = text_by_id.get(sample_id)
            if text is None:
                failures.append(f"{task}: sample_id {sample_id} not found in dataset")
                continue
            result = pipeline.predict(task, str(text))
            fused_probability = float(result["probability"])
            label = int(result["label"])
            saved_probability = float(saved["probability"])
            saved_label = 1 if saved_probability >= threshold else 0
            checked += 1
            probability_diff = abs(fused_probability - saved_probability)
            if probability_diff > 1e-6 or label != saved_label:
                failures.append(
                    f"{task}: sample {sample_id} prob {fused_probability:.8f} vs saved "
                    f"{saved_probability:.8f} (diff {probability_diff:.2e}); label {label} vs {saved_label}"
                )
        print(
            f"{task}: candidate={candidate} rule={rule} threshold={threshold} "
            f"checked={len(samples)}",
            flush=True,
        )

    print(f"checked={checked} failures={len(failures)}")
    for failure in failures:
        print("FAIL:", failure)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
