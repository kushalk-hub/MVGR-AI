# FINAL TEST EVALUATION — 00 Test Data Audit

Date: 2026-11-30  
Decision: **STOP. No valid independent test set exists for all four finalized tasks in the current artifacts.**  
Phases 2–8 were not started. No test predictions, test labels, or test metrics were generated.

## 1. Sources inspected

- Canonical finalized dataset: `10000.csv`  
  SHA-256 `736a7ea9da1835199a640f68788596185e00931f9496b9d3c7b39eac94257ad9` (matches the hash embedded in `configs/gnn_config.yaml`, `mvgr-ai-gnn-v2/configs/gnn_v2_config.yaml`, and the fusion manifest).
- Strict fusion split manifest: `reports/fusion/generated/splits/fusion_splits.json`.
- Strict finalized v1 cross-check manifest: `reports/gnn/generated/strict/manifests/all_splits.json`.
- Outer-train fit reports and predictions: `reports/fusion/generated/metrics/`, `reports/fusion/generated/predictions/`.
- Legacy split CSV: `datasets/processed/mvgr_ai_test.csv`  
  SHA-256 `e7313bdf56b29b0e3829bd6d7818c1f0b7dc1ed952a4c447391ebf06035bfb66`.
- Final fusion parameters: `reports/fusion/generated/metrics/fusion_final_validation.json`.
- Frozen model/config artifacts: GNN v1/v2 outer checkpoints, deterministic fit metadata, deterministic shipped reference (read-only), feature matrix, and preprocessing configs.

Machine-readable audit evidence is in `reports/final_test/generated/audit_data.json` and `reports/final_test/generated/legacy_test_audit.json`.

## 2. Dataset and split-manifest inspection

`10000.csv` contains 10,000 unique `sample_id` values. Its legacy `split` column is not the split used by the finalized system:

| legacy split | rows |
|---|---:|
| train | 8,569 |
| validation | 865 |
| test | 566 |

The finalized system ignores that legacy column and builds a strict group-disjoint 80/20 split inside each task cohort, with `test_ids` locked empty. Cohort sizes by `source_task`:

| source_task | rows |
|---|---:|
| BiScope | 2,843 |
| sentence-pair-task1 | 1,528 |
| exhaustive-task1 | 460 |
| sentence-pair-task2 | 1,370 |
| exhaustive-task2 | 270 |
| sentence-pair-task5 | 2,761 |
| exhaustive-task5 | 768 |

## 3. Training, validation, and OOF identifier inspection

The strict fusion manifest and the finalized v1 strict validation IDs agree exactly. All test partitions are empty. Inner OOF folds are built only inside each outer-train partition.

| track | cohort | outer train | outer validation | outer test | train∩val | inner folds cover train | inner train∩val | inner val∩outer val |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| task1 | 1,988 | 1,593 | 395 | 0 | 0 | yes | 0 | 0 |
| task2 | 1,640 | 1,312 | 328 | 0 | 0 | yes | 0 | 0 |
| task5 | 3,529 | 2,826 | 703 | 0 | 0 | yes | 0 | 0 |
| biscope_ai_only | 2,593 | 2,075 | 518 | 0 | 0 | yes | 0 | 0 |

The union of outer train + outer validation covers 9,750 of the 10,000 canonical rows. There is no held-out canonical partition for the finalized tasks.

## 4. Are genuinely unused samples available?

### 4.1 Unused rows inside the canonical dataset

250 canonical rows are not in any finalized train/validation/OOF partition:

| property | value |
|---|---|
| count | 250 |
| source_task | BiScope only |
| raw `label` | `0` for all 250 |
| `text_type` | `original` for all 250 |
| legacy split | 175 train, 35 validation, 40 test |

These are exactly the BiScope **human-control originals** excluded by `human_control_filter: {label: "0", text_type: original}` for the `biscope_ai_only` track. They are not valid samples for any of the four finalized target definitions:

- The BiScope AI-only target is `ai_original` vs `ai_paraphrased` and is restricted to raw `label == 1` rows. Human controls are outside that cohort.
- They are not PADBen rows, so they cannot be used for Task 1, Task 2, or Task 5.
- 39 of the 250 share a `source_row_id` with a used BiScope row, and 1 is a TF-IDF near-duplicate (cosine `0.9128`) of a used BiScope row (`BiScope_train_4487_0`), so they also carry direct family/duplicate leakage risk.

**Conclusion:** these are excluded controls, not an independent test set for the finalized system.

### 4.2 Legacy test CSV

`datasets/processed/mvgr_ai_test.csv` has 8,637 rows. Only 566 of its sample IDs appear in `10000.csv`; 526 of those are already used by the finalized system. The remaining 8,111 rows are outside the canonical finalized dataset.

Track-eligible legacy-only rows and leakage against the finalized 9,750 used IDs:

| track | eligible rows | label/text composition | group overlap | source-row overlap | exact-text overlap |
|---|---:|---|---:|---:|---:|
| task1 | 642 | 328 label 0, 314 label 1 | 7 | 203 | 1 |
| task2 | 380 | 43 label 0, 337 label 1 | 2 | 125 | 0 |
| task5 | 287 | 287 label 1, **0 label 0** | 0 | 72 | 0 |
| biscope_ai_only | 6,108 | 3,037 original, 3,071 paraphrased | 0 | 749 | 0 |

After removing rows with any exact group overlap, exact `source_row_id` overlap, exact normalized-text overlap, or TF-IDF near-duplicate similarity ≥ 0.85 to a used row, 6,853 legacy-only rows remain:

| track | clean rows | class composition |
|---|---:|---|
| task1 | 437 | 222 label 0, 215 label 1 |
| task2 | 255 | 31 label 0, 224 label 1 |
| task5 | 215 | **215 label 1, 0 label 0** |
| biscope_ai_only | 5,343 | 2,620 original, 2,723 paraphrased |

Even after leakage filtering, this candidate pool cannot support the required four-task evaluation:

1. **Task 5 has no class 0 (`human_original`) rows**, so minority recall, balanced accuracy, ROC-AUC, and the required per-class report cannot be computed.
2. The candidate pool is not covered by the frozen deterministic feature matrix `data/processed/fingerprinting_10k/fused_multiview_features.csv`, which contains only the 10,000 canonical sample IDs.
3. The candidate CSV lacks `graph_category`, which is part of the frozen feature/graph metadata contract.
4. GNN graph bundles and vocabularies were built from the canonical 10,000-row cohorts. Scoring these external rows would require new feature extraction and graph construction steps that were not part of the frozen evaluation path.
5. The legacy rows are from a different dataset export whose provenance is not covered by the finalized data contract; their raw `split=test` label is not evidence that they are valid for the current system.

**Conclusion:** an empty strict `test_ids` partition does not imply usable held-out samples. The only canonical unused rows are excluded controls, and the legacy test CSV is not a valid frozen-pipeline test set and cannot evaluate Task 5.

## 5. Paraphrase-family and duplicate leakage summary

| candidate pool | exact group overlap | exact source-row overlap | exact normalized-text overlap | near-duplicate hits (≥ 0.85) |
|---|---:|---:|---:|---:|
| canonical unused BiScope controls | 0 | 39 | 0 | 1 |
| legacy-only rows (before filtering) | 9 | 1,237 | 1 | 30 |
| legacy-only rows (after filtering) | 0 | 0 | 0 | 0 |

`source_row_id` is the strongest available paraphrase-family signal in this build; near-duplicate similarity uses the finalized TF-IDF 1–2 gram normalization and threshold `0.85` from `gnn_v2_config.yaml`.

## 6. Checkpoint, preprocessing, fusion, and label verification

### Checkpoints

All 32 strict outer checkpoints exist (2 families × 4 tracks × 2 views × 2 seeds). Full hashes are in `reports/final_test/generated/audit_data.json`. The checkpoints relevant to the final fusion are the `outer` files below.

| family | track | view | s42 SHA-256 (prefix) | s43 SHA-256 (prefix) |
|---|---|---|---|---|
| gnn_v1 | task1 | lexical | `601094f3aa70c291…` | `5dd2355c299c749a…` |
| gnn_v1 | task1 | syntactic | `85cb4400b582d7ed…` | `c3a0d020b3ff82aa…` |
| gnn_v1 | task2 | lexical | `b2a26f950d0bf183…` | `84efd8833ae3efc8…` |
| gnn_v1 | task2 | syntactic | `85b1347ec6f4a7a1…` | `142178d2241d436…` |
| gnn_v1 | task5 | lexical | `e244ff9ce4eb482d…` | `653a3eeb5cb039e8…` |
| gnn_v1 | task5 | syntactic | `6037bf6599998f5f…` | `5972b9afcb91de76…` |
| gnn_v1 | biscope_ai_only | lexical | `f26acdee3036b3f1…` | `89f6bdaf7011142b…` |
| gnn_v1 | biscope_ai_only | syntactic | `9d34eb0023ac942a…` | `1a3389924d1935fa…` |
| gnn_v2 | task1 | lexical | `b4a26215cd73dd04…` | `d54a8dfe74777be5…` |
| gnn_v2 | task1 | syntactic | `064d5f4d804eb297…` | `574b99b4fde868f0…` |
| gnn_v2 | task2 | lexical | `719c9b3ff50d297f…` | `723d32bc53675971…` |
| gnn_v2 | task2 | syntactic | `bdf49e5b70fc0cf5…` | `3ee930fc08b60312…` |
| gnn_v2 | task5 | lexical | `b62b4124b358d5a1…` | `149a73c447e5b49a…` |
| gnn_v2 | task5 | syntactic | `9dbf1575ce93ea8a…` | `787742456e347f5f…` |
| gnn_v2 | biscope_ai_only | lexical | `4cf6cbe25bf534d7…` | `ae1dc8c9d79fd2b4…` |
| gnn_v2 | biscope_ai_only | syntactic | `3d5e94cee1675df3…` | `60ac8707d8649ab8…` |

The finalized validation averages seed 42 and seed 43 predictions, so both seeds are part of the frozen prediction path and must be preserved together.

### Preprocessing and feature artifacts

- `configs/gnn_config.yaml` SHA-256 `7a56c9557b9e868941d07062a759863525d3ffa81d1b790a573e6ec128142bcd`.
- `mvgr-ai-gnn-v2/configs/gnn_v2_config.yaml` SHA-256 `ad26f8b5d09c5740da299d62e3bebecbe8ee09558004572cc01c36ac80054b33`.
- `configs/graph_config.yaml` SHA-256 `66d9ccdcdc766f999dd3bfc0ec8c5956fdc434f4286d484b06872dbd123cdaf2`.
- Deterministic tuning params `outputs/deterministic/tuning/xgboost_best_params.json` SHA-256 `5cb3ff950a1d518120ca53921240dba37c332a45e756a14ddbc0f506a81c5e7e`.
- Frozen feature matrix `data/processed/fingerprinting_10k/fused_multiview_features.csv` SHA-256 `054c684d85e57087617343d4cb27a7ce33bb1648d8ab9cd3b588858417b870c1`.
- Strict deterministic outer-train fit reports exist for all four tracks under `reports/fusion/generated/metrics/deterministic_{track}_outer_fit.json`; they record the train-only feature selection and preprocessor. No single pickled deterministic estimator is saved for the strict refit.
- `models/deterministic/best_model.pkl` (SHA-256 `c5b835191faf88a5de3ca40c0543b11fe926609f2b4969f7acacf5757afcdf41`) is the contaminated shipped reference and must not be used for test prediction.

Protected-artifact hashes match the fusion pre-snapshot; `reports/fusion/generated/metrics/verification.json` reports `protected_artifacts_changed: []` and `verification_passed: true`.

### Final fusion parameters and thresholds

Family order is `fit_families` from `fusion_final_validation.json`.

| task | selected candidate | rule | families | threshold | fitted parameters used by rule |
|---|---|---|---|---|---|
| task1 | deterministic+gnn_v2 | weighted | deterministic, gnn_v2 | 0.50 | weights `[0.75, 0.25]` |
| task2 | deterministic+gnn_v1+gnn_v2 | weighted | deterministic, gnn_v1, gnn_v2 | 0.50 | weights `[0.50, 0.25, 0.25]` |
| task5 | deterministic+gnn_v1 | stack | deterministic, gnn_v1 | 0.85 | coefficients `[7.36564189298425, 2.62483983419649]`, intercept `-4.75778679821465` |
| biscope_ai_only | deterministic+gnn_v1+gnn_v2 | weighted | deterministic, gnn_v1, gnn_v2 | 0.50 | weights `[0.30, 0.55, 0.15]` |

These were fitted on OOF rows only; no test labels were available or used.

### Task 5 class mapping

From `configs/gnn_config.yaml` and `mvgr-ai-gnn-v2/configs/gnn_v2_config.yaml`, `tracks.task5.class_names = ["human_original", "deep_ai_paraphrase"]` and `positive_class = 1`:

- **Class 0 = `human_original`** (minority; 196 rows in the canonical cohort).
- **Class 1 = `deep_ai_paraphrase`** (majority; 3,333 rows in the canonical cohort; 94.45% majority baseline).

The raw dataset `label` column supplies the binary target for Task 5; `text_type` must not be substituted for it.

## 7. Decision and approval request

**STOP.** There is no defensible independent test set for the finalized four-task system in the current artifacts. Using the 250 canonical unused rows would change the BiScope target definition and risk paraphrase leakage. Using the legacy test CSV would introduce out-of-contract data, new feature/graph construction, substantial family overlap before filtering, and no Task 5 minority class.

External test data collection is required before any final test metrics can be produced. Approval is requested for a collection that:

1. Uses the same four target definitions and exact class names, including both Task 5 classes with enough `human_original` examples to estimate minority recall.
2. Provides all frozen-pipeline metadata columns, including `graph_category`, plus verified `group_id` and `source_row_id` family links.
3. Is disjoint from all 9,750 used IDs at the connected-component/paraphrase-family level and has no exact or ≥0.85 TF-IDF near-duplicate overlap with training, validation, or OOF rows.
4. Records a dataset SHA-256 and an approved split manifest before any prediction.
5. Declares how the frozen feature extraction and graph construction will be applied to external rows without refitting on test labels.

No commit or push was performed.
