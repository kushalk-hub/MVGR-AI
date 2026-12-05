# Audit Findings F-1/F-2/F-3 Fixes + Browser Test + Regression

**Date:** 2026-12-05
**Predecessor:** `reports/architecture_audit/` (unchanged by this work;
this report lives outside it and does not modify any audit file or evidence).
**Evidence:** `fix_regression/evidence/` (browser screenshots, e2e regression
output, pytest output).

## Fixes applied

### F-1 — Report "Fingerprint" card hardcoded evidence (frontend)

- `frontend/src/components/dashboard/Report.tsx`: the Overview Fingerprint
  card changed from `ok={true}` / status `"Available"` / pill
  `"2 Conditions"` to `ok={null}` / status `"Not evaluated"` / pill
  `"No evidence"`, matching the Watermark card and the tab's own
  placeholder disclosure. No backend fingerprint evidence exists, so the
  card no longer claims any.
- **Browser-verified:** Analysis History → View → Report Overview now shows
  Fingerprint = "Not evaluated" / "No evidence"
  (`evidence/report_f1_fixed.png`).

### F-2 — Oversized text status code + garbled client errors

- `backend/schemas/predict.py`: removed schema-level `max_length=50000`
  from `PredictRequest.text` and `BatchPredictItem.text`, so the route's
  `MVGR_API_MAX_TEXT_CHARS` check is authoritative: single predict now
  returns a clean **413** with an explanatory `detail`; batch returns a
  **per-item error payload** (`status="error"`, reason cites the limit)
  instead of failing the whole request with 422.
- `frontend/src/lib/api.ts`: added `formatDetail()` — FastAPI validation
  `detail` arrays are now rendered as readable `field: message` text
  instead of `[object Object]`.

### F-3 — Response probability range validation

- `backend/schemas/predict.py`: added
  `Probability = Annotated[float, Field(ge=0.0, le=1.0)]` and applied it to
  `PredictResponse.probability`, `probabilities` values, and
  `family_probabilities` values (inherited by `BatchPredictResult`). A
  defective pipeline returning p > 1 or p < 0 now yields an honest **500**
  (response validation error) instead of a 200 with negative class
  probabilities. The real pipeline is unaffected (bounded by construction;
  boundary values 0.0/1.0 and null/unavailable remain valid).

## New tests — `tests/test_api_contract_fixes.py` (5 tests)

| Test | Asserts |
|---|---|
| `test_oversized_single_text_returns_413` | 50,001 chars → 413 citing `MVGR_API_MAX_TEXT_CHARS` |
| `test_oversized_batch_item_is_per_item_error` | batch isolates oversized item as error, preserves order/ids |
| `test_out_of_range_probability_is_rejected_not_200` | stub pipeline p=1.5 → 500 |
| `test_in_range_probability_still_returns_200` | stub pipeline p=0.5 → 200, all class probabilities in [0,1] |
| `test_predict_response_schema_enforces_probability_range` | schema rejects 1.5 / −0.5 / 1.2 family values; accepts 0.0/1.0/null |

Full suite after fixes: **48 passed**
(`test_api_contract_fixes` 5 + `test_api_predict_mock` 14 +
`test_real_inference_fusion` 6 + `test_integration` + `test_deterministic`).
Frontend `npm run build` (tsc + vite): passed.

## Browser testing — all four tasks (agent-browser, real servers)

Stack: `uvicorn backend.main:app` (127.0.0.1:8000) + Vite dev
(127.0.0.1:5173, `/api` proxied). For each task: selected it in *Analysis
Focus*, pasted its first untouched outer-validation text, clicked
**Analyze Text**, waited for the result panel, captured a screenshot
(`fix_regression/evidence/{task}_result.png`).

| Task | Sample (outer validation) | Browser result | Architecture shown | Saved finalized fusion p | Match |
|---|---|---|---|---|---|
| task1 | `PADBen_exhaustive-task1_train_10390_0` (108 ch) | Fused 9.75% | deterministic+gnn_v2 | 0.097500 (9.75%) | PASS (Δ 0.000 pp at 2dp) |
| task2 | `PADBen_exhaustive-task2_train_11563_0` (182 ch) | Fused 17.08% | deterministic+gnn_v1+gnn_v2 | 0.170811 (17.08%) | PASS (Δ 0.001 pp) |
| task5 | `PADBen_exhaustive-task5_train_1006_0` (124 ch) | Fused 98.40% | deterministic+gnn_v1 (stack) | 0.984022 (98.40%) | PASS (Δ 0.002 pp) |
| biscope_ai_only | `BiScope_train_10394_0` (4,296 ch) | Fused 9.88% | deterministic+gnn_v1+gnn_v2 | 0.098829 (9.88%) | PASS (Δ 0.003 pp) |

Differences are display rounding (2dp) + float32 ulp. Every panel showed
label, architecture, fusion candidate, timing, fused probability, and
per-family probabilities from the real backend ("Real backend response. No
browser heuristics and no fabricated probabilities.").

## Final regression

- `scripts/verify_real_inference_e2e.py` (8 untouched outer-validation rows
  × 4 tasks vs saved finalized fusion probabilities):
  **exit 0 — checked=32, failures=0** (`fix_regression/evidence/e2e_regression_out.txt`).
- Pytest suite: **48 passed**. Frontend build: **passed**.
- No inference code, checkpoint, fusion configuration, dataset, or saved
  validation result was modified by the fixes (schema bounds + one display
  string + client error formatting only). Inference behaviour is unchanged;
  only invalid/oversized inputs and defective-pipeline outputs are now
  rejected more honestly.

## Files changed

- `backend/schemas/predict.py` (F-2 route-authoritative limit, F-3 bounds)
- `frontend/src/lib/api.ts` (F-2 readable validation errors)
- `frontend/src/components/dashboard/Report.tsx` (F-1 honest card)
- `tests/test_api_contract_fixes.py` (new)
- `reports/frontend_integration/fix_regression/` (this report + evidence)

`reports/architecture_audit/` and its evidence were not modified.
No git commit/push was performed for this work.
