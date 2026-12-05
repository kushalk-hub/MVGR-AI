# Deterministic Branch Audit (Phase 2)

**Evidence:** `evidence/models_audit.json` (`detail.deterministic`,
`detail.deterministic_features`), `evidence/diag_out.txt`
**Pipeline under audit:** `backend/inference/features.py` (saved writeprints
vocabulary) → `extract_document_features` → reindex to saved feature order →
saved train-only median imputation + standardisation → saved XGBoost
estimator (`models/deployment/deterministic/<task>/bundle.pkl`) →
positive-class probability.

| # | Test | Expected | Actual | Numerical diff | Verdict |
|---|---|---|---|---|---|
| 2.1 | Raw-text adapter vs saved strict-validation probabilities, 6 outer rows/task (24 total) | match saved `deterministic_{task}_outer_s42.jsonl` | all 24 produced | **max_abs_diff = 0.0 (bitwise) for every task** | PASS |
| 2.2 | Branch label agreement at 0.5 | 1.0 | 1.0 (24/24) | — | PASS |
| 2.3 | Feature-vector completeness on sample texts | full vector, finite after extraction | 0 non-finite pre-imputation features on sampled validation texts; `missing_feature_count = 0` on all 24 predictions | — | PASS |
| 2.4 | Feature families present in deployed bundles | stylometric/writeprints/GLTR(/watermark) extractors run | per task ≈ stylometric 112–115, writeprints 242–244, GLTR 16, **watermark 0 selected** (F-5) | totals 370/371/371/375 | PASS (info finding) |
| 2.5 | Saved preprocessing | fitted median/mean/scale arrays, train-only | arrays present, lengths = feature counts, `fitted=True`; adapter applies `preprocessor.transform` | — | PASS |
| 2.6 | Feature ordering | saved order used; manifest order asserted vs detector at load | enforced in `DeterministicAdapter.__init__` (raises on mismatch) | — | PASS |
| 2.7 | Bundle integrity at load | SHA-256 verified vs manifest | holds for all 4 bundles (also 1.11) | — | PASS |
| 2.8 | XGBoost loading | `XGBClassifier` from deployment bundle only; shipped incompatible model never substituted | holds; shipped model reported incompatible in preflight, never loaded | — | PASS |
| 2.9 | Probability generation | finite float in [0,1], positive class | probabilities exact vs saved; adapter clamps to [0,1] and rejects non-finite | 0.0 | PASS |
| 2.10 | Empty text at adapter level | clear error, no fabricated score | `DeterministicError("text is empty")` (API layer rejects earlier with 422) | — | PASS |

## Problems discovered

- **F-5 (info):** Watermark extractor exists in the feature universe
  (`watermark__*` prefix, `has_watermark`), but the finalized strict-split
  feature selection retained **0 watermark features** in every deployed
  bundle. The branch therefore scores on stylometric + writeprints + GLTR
  only. This matches the finalized artifacts; it is not a runtime defect.
- `missing_feature_count` is computed and returned by the adapter object but
  is **not** surfaced in the `/api/predict` response. Minor observability gap.
- The adapter's internal branch `label` uses a hard-coded 0.5 threshold; this
  does not affect fusion (which consumes the probability with task-specific
  finalized thresholds).

## Recommended corrections

- None required for correctness. Optionally expose `missing_feature_count`
  in the API response for monitoring. Not applied (audit scope).

**Deterministic branch verdict: PASS**
