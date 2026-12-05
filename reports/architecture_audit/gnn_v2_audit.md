# GNN v2 Audit (Phase 4)

**Evidence:** `evidence/models_audit.json` (`detail.gnn_v2`,
`detail.graph_diagnostics` v2 entries, `detail.bert_tiny`, `detail.averaging`)
**Pipeline under audit:** raw text → strict graph builder →
`gnn_v2.data.record_to_v2_data(graph_mod="base")` → bundle vocabulary
(SHA re-verified) + normalised relation vocabulary → `V2GraphClassifier`
from `checkpoint["metadata"]["model_kwargs"]` with frozen `bundle_root`
override → sigmoid; family = mean over lexical/syntactic × seeds 42/43.

| # | Test | Expected | Actual | Numerical diff | Verdict |
|---|---|---|---|---|---|
| 4.1 | Adapter vs saved per-view/seed probabilities, 2 outer rows × (2 views × 2 seeds) per task (32 total) | match `gnn_v2_{view}_{task}_outer_s{seed}.jsonl` | all 32 produced, 0 errors | max ≤ **5.96e-08** per task; mean ≤ 1.68e-08 (float32 ulp, F-9) | PASS |
| 4.2 | Checkpoint loading + architecture | `model_kwargs` applied; all finalists GCN | 16/16 load, all `gcn`; e.g. task2: hidden 32, layers 2, dropout 0.2, pooling `attn`, residual+layer_norm on, `embedding_source=bert_tiny` | — | PASS |
| 4.3 | Module inventory (task2 lexical & syntactic) | GCN layers, LayerNorm, attention pooling present | per adapter: 2× GCNConv (SumAggregation), 2× LayerNorm, 1× AttentionPooling, NodeEncoder, BinaryMLPHead, frozen Embedding | — | PASS |
| 4.4 | BERT-Tiny WordPiece static embeddings | frozen cache aligned to bundle vocab | cache `bert_tiny_e022985d….npy` shape [2825, 128] = vocab rows; greedy WordPiece helper `_wordpiece_ids(token, vocab, unk_id)` present in `graph_model/models/embeddings.py` (prajjwal1/bert-tiny table, 128-d) | — | PASS |
| 4.5 | Bundle vocabulary | reconstruction SHA = recorded | holds for all 8 bundles (§1.10); adapter asserts at load | — | PASS |
| 4.6 | Relation vocabulary | `"kind::label"` keys normalised to tuples | adapter normalises; lexical bundle: 2 relations (+pad ⇒ num_relations 3) | — | PASS |
| 4.7 | Node/edge construction (task2 sample) | base graph mod; bidirectional edges | lexical: 26 nodes/117 edges → x [26,6], edge_index [2,234], edge_index_bi [2,260]; syntactic: 27/26 → x [27,6], bi [2,79] | — | PASS |
| 4.8 | POS handling | `pos_vocab_size=1`, empty pos vocab by design (`pos_enabled=False` in finalist kwargs) | consistent: syntactic pos ids all 0 under frozen bundle | — | PASS |
| 4.9 | Graph batching | single-graph `Batch.from_data_list` online | forward succeeds for all sampled rows | — | PASS |
| 4.10 | Seed/view averaging (`_family_gnn_v2`) | mean of exactly 4 components | manual mean = pipeline value, diff **0.0** for task1/task2/biscope | 0.0 | PASS |

## Problems discovered

- **F-9 (info):** same float32-ulp reproduction band as v1 (≤ 5.96e-08).
- Only `graph_mod="base"` is supported online (adapter raises for others) —
  correct for the finalized fusion, which was trained/selected on `base`.
- `task5` GNN v2 checkpoints exist and were audited (pass), but the pipeline
  does not load them (task5 fusion = deterministic + GNN v1 stack) — correct
  by design.

## Recommended corrections

- None required.

**GNN v2 verdict: PASS**
