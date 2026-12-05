# API and Edge-Case Audit (Phase 7)

**Evidence:** `evidence/api_audit.json`, `evidence/api_out.txt`,
`evidence/frontend_extra.json`
**Method:** FastAPI `TestClient(raise_server_exceptions=False)` against the
real app with the real pipeline (gate on via local `.env`), plus two
simulated-failure tests using temporary monkeypatching inside the audit
process only (restored afterwards; no project files changed).

| # | Test | Expected | Actual | Verdict |
|---|---|---|---|---|
| 7.1 | Empty text `""` | rejected, no prediction | 422 (schema min_length) | PASS |
| 7.2 | Whitespace-only text | rejected | 422 "text must not be blank" | PASS |
| 7.3 | Very short text `"Hi."` (task2) | contract-valid prediction or honest error | 200 ok, label `ai_generated`, p=0.6728, full contract valid (see F-6 caveat) | PASS (info) |
| 7.4 | Special characters only (`!!! ??? … 😀🎉 ***`) | no fabricated prediction | honest 500: `prediction failed: GNNV1Error: … empty graph for the supplied text` | PASS (info, F-6) |
| 7.5 | Unicode text (accents/emoji-free French paragraph, task1) | predicts normally | 200 ok, label `llm_produced_paraphrase`, contract valid | PASS |
| 7.6 | Long text (2,196 chars, task2) | predicts normally | 200 ok, `human_original` | PASS |
| 7.7 | Very long text (20,130 chars, task2) | predicts normally | 200 ok, `human_original`, `timing_ms` 22642.3 | PASS |
| 7.8 | Oversized text (50,001 chars) | rejected without prediction | rejected, but **422** from Pydantic schema instead of route's intended **413** (F-2) | **FAIL (minor)** |
| 7.9 | Invalid task `task9` | 422 with guidance | 422 "invalid task 'task9'; expected one of …" | PASS |
| 7.10 | Missing all fields `{}` | 422 | 422 | PASS |
| 7.11 | Missing `task` | 422 | 422 | PASS |
| 7.12 | Missing `text` | 422 | 422 | PASS |
| 7.13 | Wrong type (`text: 123`) | 422 | 422 string_type | PASS |
| 7.14 | Malformed JSON body | 422 | 422 json_invalid | PASS |
| 7.15 | Model selector `lex` (non-fusion) | honest unavailable, no scores | 200 `status="unavailable"`, probabilities null, reason "not enabled" | PASS |
| 7.16 | Gate off (`MVGR_ENABLE_INFERENCE=0`) | degraded health; unavailable prediction; null probs/timing | confirmed both endpoints | PASS |
| 7.17 | `GET /api/predict` (wrong method) | 405 | 405 | PASS |
| 7.18 | Unknown route | 404 | 404 | PASS |
| 7.19 | Batch empty items `[]` | 422 | 422 | PASS |
| 7.20 | Batch 65 items (>64 limit) | 422 | 422 | PASS |
| 7.21 | Batch mixed valid/invalid/blank | order preserved, isolated per-item errors | `[ok, error, error, ok]`, ids preserved (also §6.8) | PASS |
| 7.22 | Repeated identical requests | identical probability/label | task2 p=0.17081059751217254 on both calls (diff 0.0) | PASS |
| 7.23 | Model-loading failure (simulated: pipeline constructor raises) | honest 500, no fabricated score | 500 `prediction failed: RuntimeError: simulated model load failure` | PASS |
| 7.24 | Inference exception (simulated: `predict` raises) | honest 500 | 500 `prediction failed: RuntimeError: simulated inference failure` | PASS |
| 7.25 | Broken pipeline returns p=1.5 (simulated) | should be rejected/clamped | **200 with probabilities {pos: 1.5, neg: −0.5}** — no range validation (F-3) | **FAIL (minor)** |
| 7.26 | Existing test suite | green | 43 passed (integration, deterministic, fusion, API mock) | PASS |

**Score:** 24 PASS / 2 FAIL (both minor contract issues) out of 26 audit
checks (§6.x contract checks in `end_to_end_audit.md` additional).

## Problems discovered

- **F-2 (minor):** 422-vs-413 inconsistency for oversized text; the route's
  413 branch is unreachable at the default 50,000-char schema cap. Related
  frontend issue: `api.ts` stringifies FastAPI's array `detail` for schema
  422s, displaying `[object Object]`.
- **F-3 (minor):** No `ge=0/le=1` validation on response probabilities;
  only reachable via a defective pipeline (real pipeline is bounded by
  construction).
- **F-6 (info):** Symbol-only text surfaces as a 500 (empty graph) instead
  of a client-facing 422; tiny inputs like "Hi." still produce confident
  predictions. Neither fabricates output.

## Recommended corrections

- Align oversized-text handling (raise schema cap or change route status),
  parse FastAPI validation errors in `api.ts`, add probability range
  constraints, and consider a 422 for empty-graph inputs. None applied
  (audit scope: document, do not fix).

**Backend verdict: PASS** (with F-2/F-3 minor findings)
