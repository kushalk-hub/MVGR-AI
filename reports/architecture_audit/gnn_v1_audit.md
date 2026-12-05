# GNN v1 Audit (Phase 3)

**Evidence:** `evidence/models_audit.json` (`detail.gnn_v1`,
`detail.graph_diagnostics` v1 entries, `detail.averaging`), `evidence/phase1_fusion.json`
**Pipeline under audit:** raw text → `graph_engine.graph_builder.build_graph`
(strict manifests) → `record_to_data(feature_mode="aug")` → frozen token/POS
vocabularies → checkpoint architecture from `metadata.model_config` →
frozen BERT-tiny embedding cache when applicable → state dict → sigmoid;
family = mean over lexical/syntactic × seeds 42/43.

| # | Test | Expected | Actual | Numerical diff | Verdict |
|---|---|---|---|---|---|
| 3.1 | Adapter vs saved per-view/seed probabilities, 2 outer rows × (2 views × 2 seeds) per task (32 total) | match `gnn_v1_{view}_{task}_outer_s{seed}.jsonl` | all 32 produced, 0 errors | max ≤ **5.96e-08** per task; mean ≤ 1.12e-08 (float32 ulp, F-9) | PASS |
| 3.2 | Checkpoint loading + architecture reconstruction | metadata architecture applied (sage/gcn/gat per task/view) | 16/16 load; map: task1 sage/sage, task2 sage/gcn, task5 gcn/gat, biscope gcn/sage | — | PASS |
| 3.3 | Token vocabulary | train-only vocab; SHA consistent | recomputed SHA = bundle SHA for all 8 pairs (§1.8) | — | PASS |
| 3.4 | POS vocabulary (syntactic) | 16 tags, pad 0 | indices 1–16 from `*_syntactic_pos_vocab_aug.json`; lexical view correctly has no POS map | — | PASS |
| 3.5 | Node/edge construction (task2 sample text) | label-free graph; audited shapes | lexical: 26 nodes, 117 edges → x [26,6], edge_index [2,234]; syntactic: 27 nodes, 26 edges → x [27,6], edge_index [2,26] | — | PASS |
| 3.6 | Node features | 6 numeric features in `aug` mode | x width 6 in both views | — | PASS |
| 3.7 | OOV handling | unseen tokens → id 0 | sample text OOV ≈ 0.48–0.50 (train-fit vocab, min-count 2) — expected behaviour, no crash | — | PASS (info) |
| 3.8 | BERT-tiny embeddings (where `embedding_source=bert_tiny`) | cache row per vocab token | cache files keyed by vocab SHA present; rows = vocab size (§1.8) | — | PASS |
| 3.9 | Seed/view averaging (`_family_gnn_v1`) | mean of exactly 4 components (2 views × 2 seeds) | manual mean of the 4 adapter probabilities = pipeline family value, diff **0.0** for task2/task5/biscope | 0.0 | PASS |
| 3.10 | Forward pass / probability | sigmoid of single logit, finite | produced for all sampled rows; values in [0,1] | see 3.1 | PASS |

## Problems discovered

- **F-9 (info):** Probabilities reproduce saved values within float32 ulp
  (≤ 5.96e-08), not bitwise — expected for float32 CPU inference across
  batching/threading configurations. No label disagreements observed
  (fusion recomputation over all saved rows: 1.0 agreement).
- OOV rate on arbitrary new text can be substantial (~50% on the audited
  sample); those tokens share the unknown embedding. This is inherent to the
  frozen train-only vocabulary, not a defect.
- `task1` GNN v1 checkpoints exist and work, but the pipeline does not load
  them (fusion for task1 uses deterministic + GNN v2 only) — correct by
  design; audited here by direct adapter instantiation.

## Recommended corrections

- None required. If bitwise reproducibility is ever required, pin torch
  thread count and batch size 1 (not recommended; would change nothing
  semantically). Not applied (audit scope).

**GNN v1 verdict: PASS**
