# Real Inference Implementation Report (Phase 10)

**Date:** 2026-12-05
**Scope:** Convert MVGR-AI from the mock-first integration to genuine online
inference — raw text pasted in the React frontend, one of the four finalized
tasks selected, *Analyze* clicked, and a real prediction returned by the
finalized deterministic + GNN v1/v2 + fusion pipeline.
**Source of truth:** `reports/frontend_integration/real_inference_readiness.md`
**Status:** **COMPLETE — real inference is implemented, verified, and enabled
locally.** No commit or push was performed.

---

## 1. What was built

### Phase 1 — Protected-artifact manifest

- `backend/inference/artifacts.py` and `scripts/build_artifact_manifest.py`.
- `reports/frontend_integration/artifact_manifest.json`: 389 protected files
  hashed; dataset SHA-256
  `736a7ea9da1835199a640f68788596185e00931f9496b9d3c7b39eac94257ad9`
  (matches the recorded manifest); combined SHA-256
  `fb1ed7f2f94365e47e7cef8de404febbe27c16e26c5eb3ae7c5d7f5ddb1e447c`.
- Originals were never modified; the manifest is read-only.

### Phase 2 — Strict-split deterministic refit (authorized)

- `scripts/refit_deterministic_strict.py`; bundles under
  `models/deployment/deterministic/<task>/` (`bundle.pkl`,
  `preprocessing.json`, `manifest.json`, `validation_predictions.jsonl`);
  report at `models/deployment/deterministic/refit_report.json`.
- All four tasks reproduced the finalized strict-split fits **exactly**
  (`status: "exact"`, `max_abs_diff: 0.0`, `label_agreement: 1.0`).
- Strict counts (train/validation, test rows 0, train/validation overlap 0):
  task1 1593/395, task2 1312/328, task5 2826/703, biscope_ai_only 2075/518.
- The incompatible shipped `models/deterministic/best_model.pkl` was never
  used or overwritten.

### Phase 3 — Raw-text deterministic adapter

- `backend/inference/deterministic.py` + `backend/inference/features.py`:
  existing fingerprint extractors → saved feature order → saved train-only
  median imputation/standardisation → saved XGBoost estimator → positive-class
  probability.
- `scripts/verify_deterministic_adapter.py --tasks task1 task2 task5
  biscope_ai_only --limit 2`: exit 0; all 8 sampled predictions matched the
  saved strict-validation probabilities exactly (`max_abs_diff: 0.0`).

### Phase 4 — GNN v1 / v2 online adapters

- `backend/inference/gnn_v1.py`: raw text → strict graph builder → label-free
  `record_to_data(feature_mode="aug")` → frozen token/POS vocabularies →
  architecture rebuilt from `checkpoint["metadata"]["model_config"]` →
  frozen BERT-tiny embedding cache when applicable → **checkpoint state dict
  loaded** → sigmoid.
- `backend/inference/gnn_v2.py`: raw text → strict graph builder →
  `record_to_v2_data(graph_mod="base")` → bundle vocabulary reconstructed from
  `vocabulary_tokens` (SHA-256 re-verified against the bundle) → `"kind::label"`
  relation keys normalised to tuples → `V2GraphClassifier` from
  `model_kwargs` with the frozen `bundle_root` override → **state dict
  loaded** → sigmoid. Only `graph_mod="base"` is supported online.
- Family probability = mean over views (`lexical`, `syntactic`) × seeds
  (42, 43). No retraining; no checkpoint or bundle was modified.
- `scripts/verify_gnn_v1_v2_smoke.py` (task1, lexical, s42): v1
  `0.23845341801643372` vs saved `0.23845341801643372` (diff 0.0); v2
  `0.3702344596385956` vs saved `0.3702344596385956` (diff 0.0).

### Phase 5 — Finalized fusion (verbatim)

`backend/inference/fusion.py::fuse` implements the finalized arithmetic
exactly and never recomputes, tunes or calibrates anything:

| Task | Candidate | Rule | Families (order) | Weights / stack | Threshold |
|---|---|---|---|---|---|
| task1 | deterministic+gnn_v2 | weighted | deterministic, gnn_v2 | 0.75 / 0.25 | 0.50 |
| task2 | deterministic+gnn_v1+gnn_v2 | weighted | deterministic, gnn_v1, gnn_v2 | 0.5 / 0.25 / 0.25 | 0.50 |
| task5 | deterministic+gnn_v1 | stack | deterministic, gnn_v1 | coef [7.36564189298425, 2.62483983419649], intercept −4.75778679821465, sigmoid | 0.85 |
| biscope_ai_only | deterministic+gnn_v1+gnn_v2 | weighted | deterministic, gnn_v1, gnn_v2 | 0.3 / 0.55 / 0.15 | 0.50 |

Weighted rules blend positive-class **probabilities** (never logits); the
task5 stack operates on probabilities; label = positive class iff fused
probability ≥ threshold.

### Phase 6 — End-to-end pipeline

`backend/inference/pipeline.py::RealInferencePipeline` loads each branch once
(stratified by the families each task's fusion actually uses) and exposes
`family_probabilities(task, text)` and `predict(task, text)` returning the
fused probability, label, threshold, candidate/rule, and per-family
probabilities.

### Phase 7 — API rewiring

- `backend/services/prediction.py`: `ONLINE_ADAPTERS_IMPLEMENTED = True`;
  lazy singleton pipeline; real scoring behind the unchanged
  `MVGR_ENABLE_INFERENCE` gate; preflight now checks the strict-split
  deployment bundles (the incompatible shipped model is reported separately
  and is **not** counted as missing).
- `backend/schemas/predict.py`: `PredictResponse` gains `probability`,
  `family_probabilities`, and `architecture` (all nullable; `null` whenever
  `status != "ok"`). `probabilities` remains the class-keyed pair summing
  to 1, with `label == predicted_class`.
- `backend/main.py` now loads the local git-ignored `.env` (real environment
  variables still win), so `MVGR_ENABLE_INFERENCE=1` in `.env` takes effect
  for both `uvicorn backend.main:app` and `python mvgr.py serve`.
- `/api/health` and `/api/models` report `model_available=true` only when the
  gate is open **and** every task preflights clean.

### Phase 8 — Frontend display

- `frontend/src/lib/api.ts`: `PredictResponse` gains `probability`,
  `family_probabilities`, `architecture`.
- `frontend/src/components/dashboard/heuristics.ts`: `ModelEvidence` carries
  the same fields.
- `frontend/src/components/dashboard/AnalyzeText.tsx`: result panel shows the
  predicted label, task, **architecture** (`candidate`), fusion candidate,
  timing, the **fused probability**, per-family probability bars
  (deterministic / gnn_v1 / gnn_v2, as applicable), class probabilities, and
  the decision threshold. The honest "unavailable" panel is unchanged when
  the backend cannot score.

## 2. Phase 9 — Verification evidence

| Check | Result |
|---|---|
| Deterministic adapter vs saved strict validation (8 samples) | exact, `max_abs_diff: 0.0` |
| GNN v1/v2 smoke (task1 lexical s42) | exact, diff `0.0` for both families |
| End-to-end vs finalized fusion (`scripts/verify_real_inference_e2e.py`, 8 untouched outer-validation rows × 4 tasks, tolerance 1e-6, compared with the `selected_by_oof` rows of `fusion_final_validation.json`) | **32 checked, 0 failures** |
| Live HTTP smoke (real pipeline via FastAPI, task2, human-written paragraph) | `status="ok"`, label `ai_generated`, fused probability 0.6024 (deterministic 0.8373, gnn_v1 0.4097, gnn_v2 0.3254), `timing_ms` 6457.3, probabilities sum to 1 |
| Unit/API tests (`tests/test_integration.py`, `tests/test_deterministic.py`, `tests/test_real_inference_fusion.py`, `tests/test_api_predict_mock.py`) | **43 passed** |
| Frontend `npm run build` (`tsc -b && vite build`) | passed |

Test notes: `tests/test_real_inference_fusion.py` locks each task's fusion
arithmetic (weights, stack, thresholds, class names) against the registry.
The gate-off tests now set `MVGR_ENABLE_INFERENCE=0` explicitly via
`monkeypatch`, since the local `.env` enables the gate. One pre-existing
test (`test_backend_app_exposes_the_documented_routes`) was made
FastAPI-version tolerant (OpenAPI paths instead of `route.path`).

## 3. Gate and how to run

The local `.env` now sets `MVGR_ENABLE_INFERENCE=1` (verification passed;
`.env.example` keeps the safe `0` default with an updated explanation).
Set it to `0` to return honest `status="unavailable"` responses instead of
scores.

```powershell
# Terminal 1 — backend (repo root, ML-capable venv)
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000

# Terminal 2 — frontend
cd frontend
npm run dev
```

Notes:

- Models load lazily on the **first** prediction request; expect roughly
  20–30 s for that first request, then ~6 s per request on CPU (no batching
  or caching is applied, by design, to keep results exact).
- Vite proxies `/api` to `127.0.0.1:8000`; paste text, pick one of the four
  tasks, click **Analyze Text**.

## 4. Guardrails honoured

- No existing GNN checkpoint, finalized fusion weight/threshold/coefficient,
  dataset, strict split, or hyperparameter was modified. New deterministic
  artifacts live only under `models/deployment/deterministic/`.
- No calibration was added; fusion arithmetic is verbatim.
- Phase 5 human-review decisions were not modified; **Phase 5 remains
  DO NOT FREEZE** and **Phase 6 remains BLOCKED_PENDING_HUMAN_REVIEW**. The
  quoted sentence `"Results are based on strict connected-component
  validation."` remains unresolved, and the external evaluation dataset was
  not frozen.
- No commit or push was performed.

## 5. Known behavioural notes

- Predictions are CPU-only and deterministic up to floating-point thread
  scheduling; labels for normal inputs are unaffected.
- Empty/very short texts that produce an empty graph return an error
  response rather than a fabricated probability.
- `/v1/analyze` (contract-report API) is unchanged; real inference is served
  by `/api/predict` and `/api/predict/batch`.
