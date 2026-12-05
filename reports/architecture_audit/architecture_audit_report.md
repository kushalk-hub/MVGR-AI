# MVGR-AI Architecture Audit — Main Report

**Date:** 2026-12-05
**Scope:** Existing project architecture and actual working correctness only.
**Explicitly not performed:** external dataset evaluation, human review,
dataset collection/approval, retraining, calibration, hyperparameter tuning,
paper preparation, git commits/pushes.
**Method:** Read-only inspection plus executed verification. No checkpoint,
fusion configuration, dataset, or validation result was modified. Audit
scripts were run from a temp directory; the only project files written are
this report set under `reports/architecture_audit/`.

## Verdict

| # | Component | Verdict |
|---|---|---|
| 1 | Deterministic branch (XGBoost) | **PASS** |
| 2 | GNN v1 branch | **PASS** |
| 3 | GNN v2 branch | **PASS** |
| 4 | Fusion architecture | **PASS** |
| 5 | Backend (FastAPI) | **PASS** (2 minor contract findings) |
| 6 | Frontend (React) | **PASS** (1 misleading static-card finding; core prediction path uses real backend results only) |
| 7 | **Complete architecture** | **PASS** |

The complete architecture genuinely produces predictions with the intended
finalized pipeline. Every branch reproduces its saved strict-validation
probabilities: deterministic bitwise-exact (0.0), GNN branches within float32
ulp (≤ 5.96e-08), fusion recomputed independently over all 1,944 saved outer
rows with max diff 1.11e-16, and the live API matches the direct pipeline
exactly for the checked request.

## Architecture traced

```
React AnalyzeText (task selector)
  → POST /api/predict  (backend/routes/predict.py: validation, gate)
  → backend/services/prediction.py::predict_text (preflight + MVGR_ENABLE_INFERENCE gate)
  → backend/inference/pipeline.py::RealInferencePipeline
      ├─ DeterministicAdapter (strict bundles, models/deployment/deterministic/)
      ├─ GNNV1Adapter × (views × seeds)      [task2, task5, biscope]
      ├─ GNNV2Adapter × (views × seeds)      [task1, task2, biscope]
      └─ backend/inference/fusion.py::fuse   (finalized weights/stack/thresholds, verbatim)
  → PredictResponse {label, probability, probabilities, family_probabilities, architecture, timing_ms}
  → frontend toResult()/ModelResult display (no demo substitution on this path)
```

## Evidence index

| File | Contents |
|---|---|
| `evidence/phase1_fusion.json` (+ `phase1_out.txt`, `diag_out.txt`) | Manifest hash re-verification (389 files), checkpoint metadata, vocab/bundle/embedding consistency, mapping cross-checks, fusion config comparison, fusion recompute over all saved rows, preprocessor array inspection |
| `evidence/models_audit.json` (+ `models_out.txt`) | Deterministic adapter vs saved (24 samples), per-family feature diagnostics, GNN v1/v2 adapters vs saved (32 samples each), graph construction diagnostics, BERT-tiny cache, seed/view averaging, direct pipeline e2e |
| `evidence/api_audit.json` (+ `api_out.txt`) | Live TestClient audit: all-task contracts, determinism, batch, 15 edge cases, gate behavior, simulated load/inference failures |
| `evidence/frontend_extra.json` (+ `frontend_out.txt`) | Frontend source/bundle checks, ~20k-char long-text API check |
| `evidence/pytest_out.txt` | Existing suite: 43 passed (`test_integration`, `test_deterministic`, `test_real_inference_fusion`, `test_api_predict_mock`) |

Sub-reports: `artifact_integrity_report.md`, `deterministic_audit.md`,
`gnn_v1_audit.md`, `gnn_v2_audit.md`, `fusion_audit.md`,
`end_to_end_audit.md`, `api_edge_case_audit.md`.

## Findings register (documented, not fixed)

| ID | Severity | Finding | Impact |
|---|---|---|---|
| F-1 | Minor (frontend) | Report Overview "Fingerprint" card hardcodes `ok={true}` / "Available · 2 Conditions" regardless of backend evidence (the Fingerprint tab itself discloses it is a placeholder). | Misleading static evidence in a secondary view; core prediction path unaffected. |
| F-2 | Minor (backend) | Oversized text (>50,000 chars) is rejected by the Pydantic schema with **422** before the route's intended **413** can apply (413 reachable only if `MVGR_API_MAX_TEXT_CHARS` < 50,000). Frontend `api.ts` stringifies array `detail` to `[object Object]` for schema 422s. | Safe rejection, wrong/inconsistent status + garbled client message. |
| F-3 | Minor (backend) | No range validation on response `probability`/`probabilities`. A simulated broken pipeline returning p=1.5 produced a 200 response with a negative class probability. Reachable only via a defective pipeline — the real one is bounded by construction (adapter clamp, weighted average of [0,1], sigmoid stack). | Defense-in-depth gap. |
| F-4 | Info (fusion) | Summation-order ulp at the exact threshold boundary: task2 probs (0.83, 0.17, 0.17) fuse to 0.49999999999999994 (label 0) in `fuse()` vs exactly 0.5 (label 1) with `sum()` ordering. Zero label disagreements on all 1,944 saved rows. | Theoretical boundary sensitivity only. |
| F-5 | Info (deterministic) | Deployed bundles contain **0 `watermark__*` features** (stylometric/writeprints/GLTR only), although a watermark extractor exists. | Consistent with finalized feature selection; not a runtime defect. |
| F-6 | Info (GNN/API) | Special-character-only text returns an honest HTTP 500 ("empty graph") rather than 422; very short text ("Hi.") returns a normal confident prediction (p=0.67). | No misleading fabricated output; reliability caveat for tiny inputs. |
| F-7 | Info (manifest) | `combined_sha256` depends on `protected_groups()` insertion order; recomputing from the JSON file's sorted-key order yields a different value. Per-file hashes (all matching) are authoritative. | Documentation quirk. |
| F-8 | Info (performance) | First request loads all models (~28 s observed); typical request ~6 s CPU; 20,130-char text took 22.6 s inference. Frontend fetch has no timeout. | UX/latency only. |
| F-9 | Info (numerics) | GNN branch probabilities reproduce saved values within float32 ulp (≤ 5.96e-08), not bitwise. Deterministic branch is bitwise exact. | Expected for float32 CPU inference; labels unaffected on saved rows. |

## Limitations of this audit

- Browser rendering was verified by source + built-bundle inspection, not by
  driving a real browser.
- Model comparisons used bounded samples of saved outer-validation rows
  (deterministic 24, each GNN branch 32) plus exhaustive fusion recomputation
  (all 1,944 rows). The previously executed 32-sample end-to-end run was not
  repeated; this audit's direct-pipeline check used 12 fresh samples.
- A fresh clone will not contain the gitignored checkpoints/bundles; this
  audit ran against the local working tree where they exist and hash-match
  the manifest.
