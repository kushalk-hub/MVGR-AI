# Artifact Integrity Report (Phase 1)

**Evidence:** `evidence/phase1_fusion.json`, `evidence/phase1_out.txt`, `evidence/diag_out.txt`
**Method:** Re-hashed every file listed in
`reports/frontend_integration/artifact_manifest.json`; loaded all 32 GNN
checkpoints; cross-checked vocabularies, bundles, embeddings, mappings and
paths. Nothing was modified.

| # | Test | Expected | Actual | Diff / evidence | Verdict |
|---|---|---|---|---|---|
| 1.1 | Manifest file count | 389 entries | 389 entries | `phase1_fusion.json` | PASS |
| 1.2 | All manifest files present | 389/389 exist | 389/389 exist, 0 missing | — | PASS |
| 1.3 | Per-file SHA-256 + size vs manifest | all match | **389/389 match** | — | PASS |
| 1.4 | Dataset SHA-256 | `736a7ea9…57ad9` | matches recorded and manifest values | `10000.csv` | PASS |
| 1.5 | Combined manifest SHA-256 | `fb1ed7f2…447c` | matches when recomputed in `protected_groups()` order (see F-7) | diag script | PASS |
| 1.6 | GNN v1 checkpoints (16 = 4 tasks × 2 views × 2 seeds) load; metadata track/view/seed match filename; `dataset_sha256` matches; non-empty state dict | all pass | 16/16 pass | arch map below | PASS |
| 1.7 | GNN v2 checkpoints (16) same checks | all pass | 16/16 pass | all `gcn` | PASS |
| 1.8 | GNN v1 vocab ↔ bundle ↔ embedding cache | recomputed vocab SHA = bundle SHA; sizes equal; embedding rows = vocab size | all 8 task/view pairs consistent (e.g. task1/lexical 2825; sha `e022985d…ad3`) | `detail.gnn_v1_vocab` | PASS |
| 1.9 | GNN v1 POS vocabularies | present per task | 16 tags each (indices 1–16; 0 = pad), sizes identical across tasks | `detail.pos_vocabs` | PASS |
| 1.10 | GNN v2 bundle vocab reconstruction | SHA from `vocabulary_tokens` = recorded `vocabulary_sha256`; embedding rows = tokens+1 | all 8 pairs match (task1/lexical 2825 rows) | `detail.gnn_v2_bundles` | PASS |
| 1.11 | Deterministic deployment bundles | `bundle.pkl` SHA = manifest; manifest task/classes consistent; refit verification `exact` | 4/4 match; verification status `exact` for all tasks | `detail.deterministic_bundles` | PASS |
| 1.12 | Preprocessor arrays | median/mean/scale length = feature count | task1 370, task2 371, task5 371, biscope 375 — all equal; `fitted=True`, `scaled=True`, 0 dropped/constant columns | `diag_out.txt` | PASS |
| 1.13 | Feature ordering | bundle manifest order = detector `feature_names`; adapter asserts order + class mapping at load | holds (adapter constructor enforces; pipeline loads) | `deterministic.py:119-130` | PASS |
| 1.14 | Task/class mappings across registry, `gnn_v2_config.yaml`, deterministic manifests | identical everywhere | identical for all 4 tasks; positive index 1 everywhere | `detail.task_maps` | PASS |
| 1.15 | Production artifact paths (`artifacts.py` constants) | all exist | all exist | `detail.artifact_paths` | PASS |

## Checkpoint architecture map (from frozen metadata)

| Task | GNN v1 lexical | GNN v1 syntactic | GNN v2 (both views) |
|---|---|---|---|
| task1 | sage | sage | gcn |
| task2 | sage | gcn | gcn |
| task5 | gcn | gat | gcn |
| biscope_ai_only | gcn | sage | gcn |

## Problems discovered

- **F-7 (info):** `combined_sha256` is order-sensitive to `protected_groups()`
  insertion order; recomputing from the manifest JSON's key order gives a
  different digest. All 389 per-file hashes match, which is authoritative.
- No integrity failures: no missing, altered, or incompatible artifacts were
  found in the working tree at audit time. (The shipped
  `models/deterministic/best_model.pkl` remains present-but-incompatible by
  design and is never loaded for the strict fusion; the API preflight reports
  it separately.)

## Recommended corrections

- None required for integrity. Optionally document the combined-hash ordering
  convention next to `build_manifest()` (F-7). Not applied (audit scope).

**Phase 1 verdict: PASS**
