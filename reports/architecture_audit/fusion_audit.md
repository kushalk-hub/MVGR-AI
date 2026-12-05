# Fusion Audit (Phase 5)

**Evidence:** `evidence/phase1_fusion.json` (`detail.fusion_config`,
`detail.fusion_recompute`), `evidence/diag_out.txt`
**Implementation:** `backend/inference/fusion.py::fuse` + registry
`backend/services/tasks.py::FUSION`. Expected configurations were taken from
the task brief and cross-checked against
`reports/fusion/generated/metrics/fusion_final_validation.json`
(`selected_by_oof` + matching `rows[]`).

| Task | Candidate | Rule | Families (order) | Weights / stack | Threshold |
|---|---|---|---|---|---|
| task1 | deterministic+gnn_v2 | weighted | deterministic, gnn_v2 | 0.75 / 0.25 | 0.50 |
| task2 | deterministic+gnn_v1+gnn_v2 | weighted | deterministic, gnn_v1, gnn_v2 | 0.5 / 0.25 / 0.25 | 0.50 |
| task5 | deterministic+gnn_v1 | stack | deterministic, gnn_v1 | coef [7.36564189298425, 2.62483983419649], intercept −4.75778679821465, sigmoid | 0.85 |
| biscope_ai_only | deterministic+gnn_v1+gnn_v2 | weighted | deterministic, gnn_v1, gnn_v2 | 0.3 / 0.55 / 0.15 | 0.50 |

| # | Test | Expected | Actual | Numerical diff | Verdict |
|---|---|---|---|---|---|
| 5.1 | Registry vs finalized metrics (candidate, rule, families order, weights, stack coef/intercept, threshold) | exact equality | exact for all 4 tasks (incl. task5 stack values and 0.85) | 0.0 | PASS |
| 5.2 | Independent manual recomputation vs `fuse()` on a 5-point grid per family (200 combos) | identical probability + label | 199/200 identical; 1 boundary case at 1 ulp (F-4) | max 1.11e-16 | PASS (info finding) |
| 5.3 | Recompute fused probabilities from **saved** family probabilities (det outer + mean of saved v1/v2 per-view/seed files) vs saved fusion files, **all outer rows** | match saved `fusion_{task}_{candidate}_{rule}_outer.jsonl` | task1 n=395 diff 0.0; task2 n=328 diff 0.0; task5 n=703 diff 0.0; biscope n=518 max 1.11e-16; label agreement 1.0 everywhere (1,944 rows) | ≤1.11e-16 | PASS |
| 5.4 | Branch ordering / probability columns | det, v1, v2 order as in registry `families` | proved by 5.3 (any permutation would break equality) | — | PASS |
| 5.5 | Formulae | weighted: Σ wᵢ·pᵢ on probabilities (not logits); stack: sigmoid(Σ cᵢ·pᵢ + b) on probabilities | implemented exactly; recomputation matches | — | PASS |
| 5.6 | Threshold application + final label | label 1 iff p ≥ threshold | equality case verified: p=0.50 at threshold 0.50 → label 1 | — | PASS |
| 5.7 | Class mapping | positive class = registry index 1 per task | consistent (§1.14); API maps fused p to class pair summing to 1 | — | PASS |

## Problems discovered

- **F-4 (info):** Floating-point summation order at the exact threshold
  boundary. For task2 with (det, v1, v2) = (0.83, 0.17, 0.17), the
  mathematically exact fused value is 0.5; `fuse()` accumulates sequentially
  yielding 0.49999999999999994 → label 0, while an audit-side `sum()` yields
  exactly 0.5 → label 1. Probability diff 5.6e-17…1.1e-16. No label
  disagreements occur on the 1,944 saved rows. Impact: only inputs landing
  within 1 ulp of the threshold can flip; inherent to binary floating point.

## Recommended corrections

- None required. Optionally document the boundary behaviour; do not change
  arithmetic (would deviate from finalized implementation). Not applied.

**Fusion verdict: PASS**
