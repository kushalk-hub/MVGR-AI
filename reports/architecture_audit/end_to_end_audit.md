# End-to-End Audit (Phase 6)

**Evidence:** `evidence/models_audit.json` (`detail.direct_e2e`,
`detail.averaging`), `evidence/api_audit.json`, `evidence/frontend_extra.json`
**Trace:** Frontend input → `POST /api/predict` → route validation → gate +
preflight (`predict_text`) → deterministic / GNN v1 / GNN v2 raw-text
families → `fuse` → response → frontend `toResult()`/`ModelResult` display.

## Direct pipeline (in-process, 3 untouched outer-validation texts/task)

| # | Test | Expected | Actual | Numerical diff | Verdict |
|---|---|---|---|---|---|
| 6.1 | `pipeline.predict` fused probability vs saved fusion file | match | task1 max 4.66e-09; task2 max 1.68e-08; task5 max 6.15e-10; biscope max 1.04e-08 (float32 ulp propagation, F-9) | ≤1.7e-08 | PASS |
| 6.2 | Final label vs saved probability at finalized threshold | match | 3/3 per task (12/12) | — | PASS |
| 6.3 | Deterministic family inside e2e vs saved deterministic probs | match | max diff 0.0 all tasks | 0.0 | PASS |
| 6.4 | Seed/view averaging inside pipeline | family = mean of 4 components | verified per family diff 0.0 (§3.9/§4.10) | 0.0 | PASS |

## Live API (TestClient, gate on, same validation text for all tasks)

| # | Test | Expected | Actual | Verdict |
|---|---|---|---|---|
| 6.5 | `POST /api/predict` × 4 tasks | 200 `status="ok"`, contract-valid response | task1 p=0.0806 `human_produced_paraphrase`; task2 p=0.1708 `human_original`; task5 p=0.0349 `human_original`; biscope p=0.5034 `ai_paraphrased`; probabilities sum to 1, `label==predicted_class`, family keys = fusion families, `architecture` = candidate, `timing_ms` present, `missing_artifacts=[]` | PASS |
| 6.6 | API probability vs direct `pipeline.predict` (task2) | identical computation | diff **0.0** | PASS |
| 6.7 | Repeated identical request | deterministic | identical probability + label on repeat | PASS |
| 6.8 | Batch mixed valid/invalid | order preserved, per-item isolation | `[ok, error, error, ok]`, ids preserved, errors carry null probabilities | PASS |
| 6.9 | `GET /api/health`, `/api/models` (gate on) | `model_available=true`, 4 tasks available | confirmed | PASS |

## Frontend display (source + built bundle inspection; no browser driven)

| # | Test | Expected | Actual | Verdict |
|---|---|---|---|---|
| 6.10 | Single-text Analyze calls backend only | `predictText(text, focus, model)`; no heuristic scoring | confirmed in `AnalyzeText.tsx` (`analyzeText` not imported there) | PASS |
| 6.11 | No demo fallback on backend error | error shown, result cleared, explicit "No demo fallback was used" | confirmed | PASS |
| 6.12 | Result panel shows actual backend fields | label, architecture, fused + family + class probabilities, threshold, timing | `ModelResult` renders `out.*` fields; built bundle contains "Family probabilities", "Fused probability", "Real backend response", "Model unavailable" | PASS |
| 6.13 | Demo usages elsewhere are disclosed | landing demo + Report graph tab labelled demo | `HowItWorksDemo` and Report Graph tab use browser heuristics **with explicit demo labels**; Classification tab uses backend `row.res.model` when present | PASS (info) |
| 6.14 | Compare-texts tab | disclosed non-model metric | Jaccard word overlap, labelled "Demo only … not the trained model" | PASS (info) |

## Problems discovered

- **F-1 (minor):** Report Overview "Fingerprint" card hardcodes
  `ok={true}` / "Available · 2 Conditions" independent of any backend
  evidence (its own tab discloses placeholder status). The Overview card can
  mislead; the prediction path itself is unaffected.
- **F-8 (info):** First request pays one-time model-load latency (~28 s
  observed in live smoke); frontend has no fetch timeout.
- Browser rendering was not executed in this audit (static + bundle
  evidence only) — see limitation in the main report.

## Recommended corrections

- Bind the Report Fingerprint card to real evidence status or mark it
  "Unavailable/Not evaluated" (F-1). Not applied (audit scope).

**End-to-end verdict: PASS** (with F-1/F-8 documented)
