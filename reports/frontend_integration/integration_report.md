# Frontend ↔ Backend Integration Report

**Date:** 2026-12-05  
**Scope:** Mock-first integration of the existing MVGR-AI frontend with task-aware FastAPI
prediction endpoints. No real model inference was executed, no model was trained or
tuned, and no checkpoint, fusion weight, threshold, dataset, or validation result was
modified.

---

## 1. What was integrated

The existing Analyze page previously called browser-only demo heuristics
(`frontend/src/components/dashboard/heuristics.ts`) and never contacted the backend.
The page now submits the pasted text to `POST /api/predict` and renders only fields
returned by the backend.

The UI design, layout, styling, navigation, and responsive behaviour are unchanged.
The existing **Analysis Focus** dropdown is repurposed as the task selector; the
existing **Analysis Model** dropdown remains visible but is fixed to
`MVGR-AI (Multi-View)` because the finalized fusion always uses both the lexical and
syntactic views.

### Task selector mapping

| UI label | Backend task | Classes (positive class in bold) |
|---|---|---|
| AI vs Human (original) | `task2` | `human_original` vs **`ai_generated`** |
| Human vs LLM paraphrase | `task1` | `human_produced_paraphrase` vs **`llm_produced_paraphrase`** |
| Deep AI paraphrase | `task5` | `human_original` vs **`deep_ai_paraphrase`** |
| AI vs AI paraphrase | `biscope_ai_only` | `ai_original` vs **`ai_paraphrased`** |

All tasks use `positive_class = 1`.

---

## 2. Backend endpoints

Added under `/api`; the existing `/health`, `/v1/contracts/versions`, and `/v1/analyze`
endpoints are untouched.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Inference gate, artifact availability, task count |
| GET | `/api/models` | Task/class mappings, final fusion config, missing artifacts |
| POST | `/api/predict` | One text + task → prediction or honest `unavailable` |
| POST | `/api/predict/batch` | Ordered batch with per-item error isolation |

### Response contract

`POST /api/predict` returns:

```json
{
  "status": "ok | unavailable | error",
  "task": "task2",
  "classes": ["human_original", "ai_generated"],
  "positive_class": "ai_generated",
  "label": null,
  "predicted_class": null,
  "probabilities": null,
  "fusion": {
    "candidate": "deterministic+gnn_v1+gnn_v2",
    "rule": "weighted",
    "families": ["deterministic", "gnn_v1", "gnn_v2"],
    "weights": [0.5, 0.25, 0.25],
    "threshold": 0.5,
    "stack_coef": null,
    "stack_intercept": null
  },
  "reason": "...",
  "missing_artifacts": ["deterministic_fusion_estimator[task2]"],
  "artifacts": [],
  "timing_ms": null
}
```

`probabilities` and `timing_ms` are `null` unless a real model produced them. The
service never fills them with demo values, random values, or measured wall-clock time
from a non-inference path.

### Finalized fusion configuration exposed by the API

| Task | Candidate | Rule | Weights / coefficients | Threshold |
|---|---|---|---|---|
| `task1` | `deterministic+gnn_v2` | weighted | `[0.75, 0.25]` | `0.5` |
| `task2` | `deterministic+gnn_v1+gnn_v2` | weighted | `[0.5, 0.25, 0.25]` | `0.5` |
| `task5` | `deterministic+gnn_v1` | stack | coefficients `[7.36564189298425, 2.62483983419649]`, intercept `-4.75778679821465` | `0.85` |
| `biscope_ai_only` | `deterministic+gnn_v1+gnn_v2` | weighted | `[0.3, 0.55, 0.15]` | `0.5` |

The values are copied from `reports/fusion/generated/metrics/fusion_selection_oof.json`
and `fusion_final_validation.json`. The integration does not recompute them.

---

## 3. Artifact preflight

`backend/services/prediction.py` checks the artifacts required by each task's selected
fusion candidate. Results with the current checkout:

| Artifact | Status |
|---|---|
| GNN v1 outer checkpoints (`lexical`, `syntactic`) | Present for all four tasks |
| GNN v1 vocabularies | Present for all four tasks |
| GNN v2 outer checkpoints (`lexical`, `syntactic`) | Present for all four tasks |
| GNN v2 vocabulary/feature bundles | Present for all four tasks |
| Finalized fusion metrics | Present |
| Strict-split deterministic fusion estimator | **Missing — was never persisted** |
| `models/deterministic/best_model.pkl` | Present but **incompatible** (different split) |

Because the deterministic branch is part of every selected fusion candidate, every
task is reported as unavailable. The shipped `best_model.pkl` is explicitly listed as
incompatible and is never substituted.

### Inference gate

`MVGR_ENABLE_INFERENCE` defaults to `0`. With the gate closed the endpoint returns
`status="unavailable"` and a reason that names the gate. With the gate open it still
returns `status="unavailable"` because the strict-split deterministic estimator is
missing. If that estimator were later persisted, the service would still refuse to
predict until the raw-text online adapters are implemented.

No path in this integration can return `status="ok"` without a real model result.

---

## 4. Frontend changes

| File | Change |
|---|---|
| `frontend/src/lib/api.ts` | New typed fetch client for `/api/models`, `/api/predict`, `/api/predict/batch`; timeouts via `AbortSignal`, JSON validation, `ApiError` |
| `frontend/src/components/dashboard/AnalyzeText.tsx` | Async Analyze flow, loading/disabled state, four-task Focus selector, fixed multi-view model, honest unavailable panel, no demo fallback |
| `frontend/src/components/dashboard/heuristics.ts` | Added optional `ModelEvidence` on `Result`; demo functions unchanged and still labelled as demo |
| `frontend/src/components/dashboard/Report.tsx` | Classification tab renders real backend evidence when present; demo graph clearly labelled demo |
| `frontend/vite.config.ts` | Dev proxy `/api` → `http://127.0.0.1:8000` |
| `frontend/src/components/Section.tsx` | Unrelated pre-existing build fix: accept and render the optional `actionButton` prop already passed by `HowItWorksDemo.tsx` |

On backend/network failure the Analyze page shows the error and states that no demo
fallback was used. It does not compute or display a score.

---

## 5. Mocked verification

### Backend tests

`tests/test_api_predict_mock.py` — **13 passed**. The tests monkeypatch the prediction
service; no model is loaded and no real inference runs.

Covered:

- `/api/health` and `/api/models` response shape and task list
- Empty text (`""` and whitespace) → `422`
- Invalid task → `422`
- Oversized text → `413`
- Unavailable response: `probabilities=null`, `label=null`, `timing_ms=null`, missing artifact listed
- Non-fusion model selector rejected
- Gate enabled but artifacts missing → explicit blocked reason
- Mocked success: exact schema, probabilities sum to 1, label/predicted class consistent
- Batch order preserved; invalid task and blank item isolated per item
- Empty batch → `422`
- Backend exception → honest `500` for single, per-item `error` for batch

Run:

```powershell
C:\Users\kusha\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests\test_api_predict_mock.py -q
```

`ruff check` over every new/changed backend file also passes.

The repository `.venv` currently does not include FastAPI; the tests above were run
with the system Python 3.12 that has FastAPI, pytest, and httpx installed.

### Frontend build

```powershell
cd frontend
npm run build
```

Result: `tsc -b` clean, Vite build succeeded (1954 modules).

### Live HTTP connectivity

Started `uvicorn backend.main:app` on `127.0.0.1:8123` with the gate closed:

- `GET /api/health` → `200`, `status="degraded"`, `model_available=false`
- `POST /api/predict` with `task2` → `200`, `status="unavailable"`,
  `probabilities=null`, `timing_ms=null`, missing deterministic estimator listed

No prediction, score, or timing was fabricated.

---

## 6. How to run locally

Terminal 1 (backend, from repository root; use the ML-capable venv — the API
loads the local `.env`, which sets `MVGR_ENABLE_INFERENCE=1`):

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000
```

Terminal 2 (frontend):

```powershell
cd frontend
npm run dev
```

Vite proxies `/api` to `127.0.0.1:8000`. Models load lazily on the first
prediction request (~20–30 s once, then ~6 s per request on CPU). The Analyze
page shows the real prediction: label, architecture/fusion candidate, timing,
fused probability, per-family probabilities, class probabilities, and the
decision threshold. See
`reports/frontend_integration/real_inference_implementation_report.md`.

---

## 7. Deferred: real inference authorization — SUPERSEDED, completed

> **Update (2026-12-05):** The steps below have since been implemented and
> verified end-to-end (strict-split deterministic refit persisted under
> `models/deployment/deterministic/`, raw-text adapters for all three
> families, verbatim finalized fusion, 32/32 untouched validation rows
> reproduced exactly). The local gate is open (`MVGR_ENABLE_INFERENCE=1`).
> Full details:
> `reports/frontend_integration/real_inference_implementation_report.md`.
> Phase 5/6 human-review decisions are unchanged.

Real inference was deferred pending, at minimum:

1. Persisting the refit strict-split deterministic fusion estimator for each task
   (or an equivalent authorized artifact), and recording its hash.
2. Implementing the raw-text online adapter for that estimator: feature extraction
   through the existing fingerprinting pipeline, train-only feature alignment,
   preprocessing, and positive-class probability.
3. Implementing GNN v1 online inference: `graph_engine.graph_builder.build_graph` →
   `record_to_data` → saved vocabulary → checkpoint model construction, for both views.
4. Implementing GNN v2 online inference: graph build → `record_to_v2_data` →
   checkpoint bundle vocabulary/relation vocabulary → `V2GraphClassifier`, for both views.
5. Applying the finalized fusion rule and threshold without re-fitting.
6. Adding an end-to-end verification against known validation rows and publishing the
   comparison report.
7. Explicit human authorization to run real inference.

Those steps are now complete; `/api/predict` returns real predictions when
the gate is open and honest `status="unavailable"` responses when it is not.

---

## 8. Guardrails honoured

- No retraining of GNN checkpoints, tuning, checkpoint writes, fusion changes,
  or threshold changes. (The one authorized exception: the strict-split
  deterministic refit persisted as new bundles under
  `models/deployment/deterministic/` — see the Phase 10 report.)
- No Phase 6 evaluation and no change to Phase 5/6 decisions.
- No commit or push.
- No fabrication of probabilities, labels, or processing times.
- No silent substitution of the incompatible `models/deterministic/best_model.pkl`.
- Existing frontend visual design preserved.
