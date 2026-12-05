# Real Inference Readiness Audit

**Date:** 2026-12-05  
**Scope:** Read-only audit of the finalized deterministic, GNN v1, GNN v2, and fusion
artifacts against the requirements of real online inference.  
**Status:** **BLOCKED — real inference is not ready.**  
**Activity:** No model inference was executed. No model was trained, tuned, or calibrated.
No checkpoint, fusion weight, threshold, dataset, or validation result was modified.
No commit or push was performed. `MVGR_ENABLE_INFERENCE` remains `0`.

---

## 1. Executive verdict

The finalized artifacts are **sufficient to reconstruct the GNN v1/v2 branches and the
fusion arithmetic**, but **not sufficient to reconstruct the strict-split deterministic
branch** without retraining, and **no raw-text online adapter exists** for any branch.

| Component | Artifacts | Online adapter | Exact online inference possible today? |
|---|---|---|---|
| Deterministic (XGBoost) | Fit reports + prediction files only; fitted estimator and preprocessing statistics **not persisted** | **Missing** | **No** |
| GNN v1 | 16 outer checkpoints + vocabularies + POS vocabularies + bundles + frozen embedding cache + predictions | **Missing** | **No (artifacts are compatible)** |
| GNN v2 | 16 outer checkpoints + bundles (vocab tokens, relation vocab, numeric feature list, graphs) + frozen embedding cache + predictions | **Missing** | **No (artifacts are compatible)** |
| Fusion rule | Finalized per-task rule, weights/coefficients, intercepts, thresholds | **Missing** (trivial, but blocked by upstream) | **No** |

**Bottom line:**

1. The strict-split deterministic estimator and the train-only preprocessing statistics
   (`median_values`, `mean_values`, `scale_values`) were never written to disk. They
   cannot be recovered from the saved fit reports, predictions, or any other artifact.
   Reconstructing them requires **re-running the strict-split fit**, i.e. a retrain.
2. The shipped `models/deterministic/best_model.pkl` is from a **different split** and is
   explicitly **incompatible**. It must not be substituted.
3. GNN v1/v2 checkpoints and bundles are internally consistent (vocabulary SHA matches
   across checkpoint, bundle, and embedding cache; class names match the task registry).
4. No endpoint may return `status="ok"` until the deterministic branch is resolved **and**
   raw-text online adapters for all required families are implemented **and** human
   authorization to run real inference is granted.

---

## 2. Scope, method, and evidence

### 2.1 What was inspected

- `detection/train_models.py`, `detection/preprocessing.py`, `detection/text_features.py`,
  `detection/predictor.py`, `detection/feature_alignment.py`
- `mvgr-ai-fusion/fusion_research/{deterministic,gnn,fusion,context,paths}.py`
- `graph_engine/graph_builder/`, `graph_model/datasets/{graph_dataset,graph_loader,vocabulary}.py`,
  `graph_model/models/{base,embeddings,classification_head}.py`,
  `graph_model/training/trainer.py`
- `mvgr-ai-gnn-v2/gnn_v2/{data,models,trainer}.py`
- `backend/services/{prediction,tasks}.py`
- Finalized metrics under `reports/fusion/generated/metrics/`
- Checkpoints, vocabularies, bundles, embedding caches, and predictions under
  `reports/fusion/generated/`
- The shipped deterministic bundle under `models/deterministic/`

### 2.2 What was executed

Only metadata reads: JSON parsing, SHA comparisons, tensor shape/key inspection with
`torch.load(..., map_location="cpu")`, and file-existence checks. No forward pass, no
`predict`, no `predict_proba`, no model construction with evaluation, no fitting.

### 2.3 Repository conventions

- Strict outer split: connected-component split; outer validation is the untouched
  evaluation partition.
- Inner OOF folds are built inside the outer train rows only.
- GNN family probability = mean over the **two views** (`lexical`, `syntactic`) and the
  **two seeds** (`s42`, `s43`). The deterministic family is seed-independent (one file).
- Positive class is always index `1`.

### 2.4 Artifact inventory

| Artifact | Path | Present | Compatible with strict fusion | Role |
|---|---|---|---|---|
| Strict deterministic estimator | `reports/fusion/generated/estimators/deterministic_<task>_outer.pkl` | **No** | — | Required scoring function |
| Strict deterministic preprocessing arrays | inside a `DetectorBundle` | **No** | — | Required transform (median/mean/scale) |
| Strict deterministic fit reports | `reports/fusion/generated/metrics/deterministic_<task>_outer_fit.json` | Yes | Informational | Feature names, params, counts |
| Strict deterministic predictions | `reports/fusion/generated/predictions/deterministic_<task>_outer_s42.jsonl` | Yes | Informational | Probabilities only; not the model |
| Shipped deterministic bundle | `models/deterministic/best_model.pkl` | Yes | **No (different split)** | Must not be substituted |
| Shipped deterministic metadata | `models/deterministic/model_metadata.json` | Yes | **No (different split)** | Documents the incompatible split |
| GNN v1 checkpoints | `reports/fusion/generated/v1/outer/checkpoints/*.pt` | Yes (16) | Yes | v1 model weights |
| GNN v1 vocabularies | `reports/fusion/generated/v1/outer/vocabularies/*.json` | Yes (12) | Yes | Token + POS vocabularies |
| GNN v1 bundles | `reports/fusion/generated/bundles/v1/outer/pt_aug/<task>/<view>.pt` | Yes (8) | Yes | Label-free graphs + vocab SHA |
| GNN v1 embedding cache | `reports/fusion/generated/v1/outer/embeddings/*.npy` | Yes (8) | Yes | Frozen BERT-tiny matrices |
| GNN v1 predictions | `reports/fusion/generated/predictions/gnn_v1_*_outer_s{42,43}.jsonl` | Yes | Yes | Verification reference |
| GNN v2 checkpoints | `reports/fusion/generated/v2/outer/checkpoints/*.pt` | Yes (16) | Yes | v2 model weights + `model_kwargs` |
| GNN v2 bundles | `reports/fusion/generated/bundles/v2/outer/base/<task>/<view>.pt` | Yes (8) | Yes | Vocabulary tokens, relation vocab, graphs |
| GNN v2 embedding cache | `reports/fusion/generated/bundles/v2/outer/bert_static/*.npy` | Yes (8) | Yes | Frozen BERT-tiny matrices |
| GNN v2 predictions | `reports/fusion/generated/predictions/gnn_v2_*_outer_s{42,43}.jsonl` | Yes | Yes | Verification reference |
| Fusion metrics | `reports/fusion/generated/metrics/fusion_{selection_oof,final_validation,seed_consistency}.json` | Yes | Yes | Weights, coefficients, thresholds |
| Strict graph build report | `reports/gnn/generated/strict/manifests/graph_build_report.json` | Yes | Yes | `config_id`, build IDs, spec version |
| Raw-text feature bridge | `detection/text_features.py` → `scripts/fingerprint_pipeline.py` | Yes | Yes (runtime) | Deterministic feature extraction |
| GLTR GPT-2 resources | `models/gltr/gpt2/` | Yes | Yes (runtime) | Fingerprint feature dependency |
| Full feature matrix | `data/processed/fingerprinting_10k/fused_multiview_features.csv` | Yes (376 columns) | Informational only | Covers all 10k rows; must not be used to fit strict inference |

---

## 3. Deterministic branch

### 3.1 Finalized strict-split fits

Source: `reports/fusion/generated/metrics/deterministic_<task>_outer_fit.json`.

| Task | Strict train rows | Strict validation rows | Candidate features | Selected features | Dropped constant | Dropped correlated | Preprocessor feature names |
|---|---:|---:|---:|---:|---:|---:|---:|
| `task1` | 1,593 | 395 | 375 | 370 | 3 | 2 | 370 |
| `task2` | 1,312 | 328 | 375 | 371 | 0 | 4 | 371 |
| `task5` | 2,826 | 703 | 375 | 371 | 1 | 3 | 371 |
| `biscope_ai_only` | 2,075 | 518 | 375 | 375 | 0 | 0 | 375 |

Estimator and shared parameters (identical for all four tasks):

```json
{
  "estimator": "xgboost",
  "params": {
    "colsample_bytree": 0.8,
    "learning_rate": 0.1,
    "max_depth": 10,
    "n_estimators": 600,
    "reg_lambda": 2.0,
    "subsample": 1.0
  }
}
```

`fit_final` builds `XGBClassifier` with the branch defaults, which include
`random_state=42`, `tree_method="hist"`, and `eval_metric="logloss"`. The strict fit
report records only the six tuned parameters above; it does **not** record the seed,
thread count, or library versions.

### 3.2 What was actually persisted

Per task, `detection/train_models.py::fit_final` returns a fitted estimator, and
`mvgr-ai-fusion/fusion_research/deterministic.py::fit_and_predict` uses it to write:

- a prediction file: `reports/fusion/generated/predictions/deterministic_<task>_outer_s42.jsonl`
  (positive-class probabilities only), and
- a fit report: `reports/fusion/generated/metrics/deterministic_<task>_outer_fit.json`.

The fit report contains:

- `feature_selection`: counts and the `dropped_constant` / `dropped_correlated` lists.
  `selected_features` is stored as an **integer count**, not a list.
- `preprocessor`: `feature_names` (the ordered selected feature list), `dropped_columns`,
  `constant_columns`, and counts/flags.
- `estimator` name and tuned `params`.
- `prediction_file` path.

The fit report **does not contain**:

- the fitted XGBoost model (trees, leaf values, `classes_`),
- `median_values`, `mean_values`, or `scale_values`,
- any pickled `DetectorBundle`.

`reports/fusion/generated/estimators/` **does not exist**. No `deterministic_<task>_outer.pkl`
or `.joblib` was ever written.

### 3.3 What can and cannot be reconstructed

| Item | Reconstructible from saved artifacts? | Evidence / blocker |
|---|---|---|
| Selected feature names and order | **Yes** | `preprocessor.feature_names` (ordered) plus `dropped_columns` |
| Which features were dropped and why | **Yes** | `feature_selection.dropped_constant` / `dropped_correlated` |
| Feature-selection logic | **Yes** (metadata) | `fitted_on: "train_split_only"`; selected names are recorded |
| Raw-text feature extraction | **Partially** | `detection/text_features.py` bridges to `scripts/fingerprint_pipeline.py`; needs GLTR GPT-2 resources at `models/gltr/gpt2/` (present) |
| Train-only median imputation values | **No** | `Preprocessor.to_dict()` omits `median_values` |
| Train-only mean / scale values | **No** | `Preprocessor.to_dict()` omits `mean_values` / `scale_values` |
| Fitted XGBoost estimator | **No** | Never persisted; `estimators/` absent |
| Exact deterministic probability for new text | **No** | Requires both missing pieces above |

**Verdict:** the deterministic branch cannot be reconstructed without retraining. You can
rebuild the *feature space*, but not the *transform* or the *scoring function*. A refit on
the strict train rows using the recorded parameters, seed `42`, and the same XGBoost
version would produce a functionally equivalent model, but:
- it is a **new training run**, which this audit is not authorized to perform;
- exact byte/tree identity is not guaranteed across XGBoost versions or CPU thread
  counts (`n_jobs=-1`).

### 3.4 Why the shipped model is incompatible

`models/deterministic/best_model.pkl` and `models/deterministic/model_metadata.json`:

| Field | Shipped model | Strict fusion refit |
|---|---|---|
| Split column / manifest | `model_split` / `man_20ddf272c292efbc8c8c` | strict connected-component outer split |
| Train rows | 6,978 | 1,593 / 1,312 / 2,826 / 2,075 |
| Validation rows | 1,518 | 395 / 328 / 703 / 518 |
| Test rows | 1,504 | not used (empty test partition) |
| Feature count | 375 | 370 / 371 / 371 / 375 |
| Selection | unfiltered 375 | train-only selection per task |
| Preprocessing | median/standard, train only | median/standard, strict train only |
| Selection metric | validation ROC-AUC | not applicable to the strict refit |

The shipped model was fitted on a different `model_split` partition, not on the strict
connected-component partition used by the GNN branches and fusion. It is therefore not
the strict-split model: using it would not reproduce the finalized fusion and may
contaminate strict validation rows. It is reported as `compatible: false` and is never
substituted.

The `deterministic_shipped_<task>_outer_s42.jsonl` files are *contaminated reference*
predictions produced by the shipped model on the strict validation rows. They are useful
only as a diagnostic and are **not** a valid fusion branch.

---

## 4. GNN v1 branch

### 4.1 Artifacts present

- Checkpoints: `reports/fusion/generated/v1/outer/checkpoints/`
  - 16 files: 4 tasks × 2 views (`lexical`, `syntactic`) × 2 seeds (`s42`, `s43`).
- Vocabularies: `reports/fusion/generated/v1/outer/vocabularies/`
  - `{task}_{view}_vocab_aug.json` and `{task}_syntactic_pos_vocab_aug.json` for all tasks.
- Graph bundles: `reports/fusion/generated/bundles/v1/outer/pt_aug/{task}/{view}.pt`
  - Contains `graphs` (PyG `Data`), `view`, `feature_mode="aug"`, `numeric_features`,
    `vocabulary_sha256`, `vocabulary_size`, `pos_vocab_size`, `rel_vocab_size`,
    `graph_build_id`.
- Frozen embedding caches: `reports/fusion/generated/v1/outer/embeddings/`
  - 8 `bert_tiny_<vocab_sha>.npy` files.
- Predictions: `reports/fusion/generated/predictions/gnn_v1_{lexical,syntactic}_<task>_outer_s{42,43}.jsonl`.

**Integrity check (verified):** for every task/view, the checkpoint
`metadata.vocabulary_sha256` equals the vocabulary JSON `sha256`, and the corresponding
`bert_tiny_<sha>.npy` cache exists. All 16 checkpoint `class_names` match the task registry.

### 4.2 Architecture per task/view (seed 42)

Source: checkpoint `metadata` and `model_config`.

| Task | View | Architecture | Embedding | `embedding_dim` | Hidden | Layers | Pooling | POS vocab | `use_edge_attr` | `use_edge_rel` |
|---|---|---|---|---|---:|---:|---|---:|---|---|
| `task1` | lexical | `sage` | `bert_tiny` | 128 | 64 | 2 | `mean` | 1 | True | False |
| `task1` | syntactic | `sage` | `bert_tiny` | 128 | 64 | 2 | `mean` | 17 | True | False |
| `task2` | lexical | `sage` | `bert_tiny` | 128 | 64 | 2 | `mean` | 1 | True | False |
| `task2` | syntactic | `gcn` | `bert_tiny` | 128 | 64 | 2 | `mean` | 17 | True | False |
| `task5` | lexical | `gcn` | `bert_tiny` | 128 | 64 | 2 | `mean` | 1 | True | False |
| `task5` | syntactic | `gat` | `learned` | 32 | 64 | 2 | `mean` | 17 | True | False |
| `biscope_ai_only` | lexical | `gcn` | `bert_tiny` | 128 | 64 | 2 | `mean` | 1 | True | False |
| `biscope_ai_only` | syntactic | `sage` | `bert_tiny` | 128 | 64 | 2 | `mean` | 17 | True | False |

Notes:
- All bundles use `feature_mode="aug"` and 6 numeric node features:
  `is_stopword`, `is_punctuation`, `position_norm`, `degree_norm`,
  `edge_weight_mean`, `edge_distance_mean`.
- The metadata `model_config.numeric_features` lists only the 4 base features, but
  `numeric_feature_count` is 6 and the bundle `numeric_features` lists 6. The bundle is
  authoritative.
- `use_edge_attr=true` means: GAT consumes `edge_attr` directly; GCN consumes
  `edge_attr[:, 0]` as `edge_weight`; SAGE ignores edge attributes and sees edge
  information only through the augmented node features.
- Syntactic views have `pos_vocab_size=17`; the POS embedding is part of the model.
- `task5` syntactic uses a learned 32-dimensional token embedding, not BERT-tiny.

### 4.3 Required online pipeline (not implemented)

For each task and view:

1. Build one graph record from raw text with
   `graph_engine.graph_builder.build_graph(view, sample_id=..., text=...,
   graph_build_id=..., config_id=..., view_config=..., graph_spec_version="1.0.0")`,
   using the exact `configs/graph_config.yaml` view configs and the strict build IDs.
2. Load the saved token vocabulary
   `reports/fusion/generated/v1/outer/vocabularies/{task}_{view}_vocab_aug.json`
   via `TokenVocabulary.load`.
3. For syntactic views, load `{task}_syntactic_pos_vocab_aug.json` and pass
   `pos_to_index` to `record_to_data`.
4. Convert the record to a PyG `Data` with
   `graph_model.datasets.graph_dataset.record_to_data(record, vocabulary, view=view,
   feature_mode="aug", pos_to_index=...)`.
5. Build the model with
   `graph_model.models.base.build_model(config, architecture=..., vocabulary_size=...,
   numeric_feature_count=6, pos_vocab_size=..., pretrained_embeddings=...,
   rel_vocab_size=...)`, using the checkpoint `model_config` overrides
   (`embedding_dim` 128 or 32, `hidden_dim` 64, `layers` 2, `dropout` 0.2,
   `pooling` `mean`, `gat_heads` 2, `use_edge_attr` true, `use_edge_rel` false).
6. For BERT-tiny variants, build the frozen embedding matrix with
   `embedding_matrix(tokens=vocabulary_tokens(vocab_path), embedding_dim=128,
   source="bert_tiny", cache_dir="reports/fusion/generated/v1/outer/embeddings",
   cache_key=<vocabulary_sha256>)`. For `task5` syntactic, pass `pretrained_embeddings=None`.
7. Load `checkpoint["model_state_dict"]` into the model, call `model.eval()`, batch the
   `Data` object, run the forward pass, and apply `sigmoid(logit)`.
8. Average the two view probabilities (and both seeds) to get the v1 family probability.

**Missing online components:**
- a raw-text graph construction adapter wired to the strict build config,
- a checkpoint-to-model loader that applies the recorded architecture overrides,
- POS vocabulary loading for syntactic models,
- embedding-matrix resolution from the outer cache,
- batching and CPU device handling.

**Device:** all checkpoints record `device="cpu"`. The branch is CPU-only. No CUDA path is
needed or configured.

**Output:** one positive-class probability per view; `p_v1 = mean(p_lexical, p_syntactic)`
across the required seeds.

---

## 5. GNN v2 branch

### 5.1 Artifacts present

- Checkpoints: `reports/fusion/generated/v2/outer/checkpoints/`
  - 16 files: 4 tasks × 2 views × 2 seeds.
- Bundles: `reports/fusion/generated/bundles/v2/outer/base/{task}/{view}.pt`
  - Contains `vocabulary_tokens` (ordered list, index 0 = padding), `vocabulary_sha256`,
    `vocabulary_size`, `pos_vocab_size`, `num_relations`, `relation_vocab` (string keys
    such as `"cooccurrence::"`), `numeric_features` (6 entries), `graphs` (PyG `Data`),
    `train_ids`, `validation_ids`, and class counts.
- Frozen embedding caches: `reports/fusion/generated/bundles/v2/outer/bert_static/`
  - 8 `bert_tiny_<vocab_sha>.npy` files.
- Predictions: `reports/fusion/generated/predictions/gnn_v2_{lexical,syntactic}_<task>_outer_s{42,43}.jsonl`.

**Integrity check (verified):** for every task/view, the checkpoint
`metadata.vocabulary_sha256` equals the bundle `vocabulary_sha256`, and the corresponding
`bert_static` cache exists. All 16 checkpoint `class_names` match the task registry.

### 5.2 Architecture per task/view (all finalists)

Source: checkpoint `metadata.model_kwargs`.

All eight v2 finalists share:

```json
{
  "architecture": "gcn",
  "pooling": "attn",
  "hidden_dim": 32,
  "layers": 2,
  "dropout": 0.2,
  "residual": true,
  "layer_norm": true,
  "embedding_source": "bert_tiny",
  "context_enabled": false,
  "pos_enabled": false,
  "rel_enabled": false,
  "position_enabled": false,
  "sage_aggregator": "mean"
}
```

| Task | View | Architecture | Pooling | Hidden | Layers | Embedding | Context | POS | Relation | Position |
|---|---|---|---|---:|---:|---|---|---|---|---|
| `task1` | lexical | `gcn` | `attn` | 32 | 2 | `bert_tiny` | off | off | off | off |
| `task1` | syntactic | `gcn` | `attn` | 32 | 2 | `bert_tiny` | off | off | off | off |
| `task2` | lexical | `gcn` | `attn` | 32 | 2 | `bert_tiny` | off | off | off | off |
| `task2` | syntactic | `gcn` | `attn` | 32 | 2 | `bert_tiny` | off | off | off | off |
| `task5` | lexical | `gcn` | `attn` | 32 | 2 | `bert_tiny` | off | off | off | off |
| `task5` | syntactic | `gcn` | `attn` | 32 | 2 | `bert_tiny` | off | off | off | off |
| `biscope_ai_only` | lexical | `gcn` | `attn` | 32 | 2 | `bert_tiny` | off | off | off | off |
| `biscope_ai_only` | syntactic | `gcn` | `attn` | 32 | 2 | `bert_tiny` | off | off | off | off |

### 5.3 Required online pipeline (not implemented)

For each task and view:

1. Build one graph record from raw text with `graph_engine.graph_builder.build_graph` as in
   the v1 pipeline, using the exact strict graph config.
2. Load the bundle `reports/fusion/generated/bundles/v2/outer/base/{task}/{view}.pt`.
3. Reconstruct a `graph_model.datasets.vocabulary.TokenVocabulary` from
   `bundle["vocabulary_tokens"]` (index 0 = padding; token indices are 1-based), preserving
   the recorded `vocabulary_sha256`.
4. Convert `bundle["relation_vocab"]` from string keys of the form `"kind::label"` to
   tuple keys `(kind, label)` before calling `record_to_v2_data`; the recorded self-loop
   key is `"self_loop::"` and the lexical base key is `"cooccurrence::"`.
5. Convert the record with
   `mvgr-ai-gnn-v2.gnn_v2.data.record_to_v2_data(record, view=view, graph_mod="base",
   cfg=config, vocabulary=vocabulary, pos_vocab=<from bundle>, relation_vocab=<tuple keys>,
   contextual=None, semantic_table=None)`.
6. Build the model with
   `V2GraphClassifier(bundle=bundle, config=config, **checkpoint["metadata"]["model_kwargs"])`.
   The `config` must point `graph.bundle_root` at
   `reports/fusion/generated/bundles/v2/outer` so the frozen embedding matrix is read from
   `.../outer/bert_static`, not from the default `mvgr-ai-gnn-v2/data/bundles`.
7. Load `checkpoint["model_state_dict"]`, call `model.eval()`, batch the `Data` object, run
   the forward pass, and apply `sigmoid(logit)`.
8. Average the two view probabilities (and both seeds) to get the v2 family probability.

**Missing online components:**
- a raw-text graph construction adapter,
- a bundle-to-vocabulary reconstruction helper,
- relation-vocabulary key normalization,
- bundle-root override for the frozen embedding cache,
- a checkpoint-to-model loader using `metadata.model_kwargs`,
- batching and CPU device handling.

**Device:** all checkpoints record `device="cpu"`. The branch is CPU-only.

**Output:** one positive-class probability per view; `p_v2 = mean(p_lexical, p_syntactic)`
across the required seeds.

---

## 6. Fusion per task

Source: `reports/fusion/generated/metrics/fusion_selection_oof.json` and
`fusion_final_validation.json`.

### 6.1 Finalized configuration

| Task | Candidate | Families | Rule | Weights / coefficients | Intercept | Threshold | Positive class (index 1) |
|---|---|---|---|---|---:|---:|---|
| `task1` | `deterministic+gnn_v2` | deterministic, gnn_v2 | weighted | `[0.75, 0.25]` | — | 0.5 | `llm_produced_paraphrase` |
| `task2` | `deterministic+gnn_v1+gnn_v2` | deterministic, gnn_v1, gnn_v2 | weighted | `[0.5, 0.25, 0.25]` | — | 0.5 | `ai_generated` |
| `task5` | `deterministic+gnn_v1` | deterministic, gnn_v1 | stack | `[7.36564189298425, 2.62483983419649]` | `-4.75778679821465` | 0.85 | `deep_ai_paraphrase` |
| `biscope_ai_only` | `deterministic+gnn_v1+gnn_v2` | deterministic, gnn_v1, gnn_v2 | weighted | `[0.3, 0.55, 0.15]` | — | 0.5 | `ai_paraphrased` |

Class mappings:

| Task | Class 0 | Class 1 (positive) |
|---|---|---|
| `task1` | `human_produced_paraphrase` | `llm_produced_paraphrase` |
| `task2` | `human_original` | `ai_generated` |
| `task5` | `human_original` | `deep_ai_paraphrase` |
| `biscope_ai_only` | `ai_original` | `ai_paraphrased` |

### 6.2 Exact combination arithmetic

Let `p_det`, `p_v1`, `p_v2` be the family positive-class probabilities.

**Weighted tasks (`task1`, `task2`, `biscope_ai_only`):**

```text
p_fused = w_det * p_det + w_v1 * p_v1 + w_v2 * p_v2
label   = 1 if p_fused >= threshold else 0
```

Weights are applied to probabilities, not logits. `p_v1` and `p_v2` are means over views
and seeds; `p_det` is a single seed-independent probability.

**Stack task (`task5`):**

```text
z       = 7.36564189298425 * p_det + 2.62483983419649 * p_v1 + (-4.75778679821465)
p_fused = 1 / (1 + exp(-z))
label   = 1 if p_fused >= 0.85 else 0
```

The stack coefficients operate on the **raw family probabilities** (the OOF logistic
regression was fitted on the probability matrix), not on logits of the family
probabilities. The threshold `0.85` is applied to the stack output.

The fitted `weights` for `task5` (`[0.65, 0.35]`) are recorded but unused by the stack
rule. The backend uses the stack coefficients and intercept.

### 6.3 Missing fusion dependencies

The fusion arithmetic itself is fully specified and trivial to implement. It is blocked
because:

- `p_det` is unavailable (Section 3), and
- `p_v1` / `p_v2` are unavailable without the raw-text adapters (Sections 4 and 5).

No fusion weight, coefficient, intercept, or threshold needs to be recomputed.

### 6.4 Seed and view averaging

For a single online request, the GNN predictor must reproduce the training-time averaging:

- `p_v1 = mean(p_v1_lexical, p_v1_syntactic)` across both required seeds (42 and 43);
- `p_v2 = mean(p_v2_lexical, p_v2_syntactic)` across both seeds (42 and 43);
- `p_det` is a single value (the deterministic refit is seed-independent).

If the online runtime loads only seed-42 checkpoints, the result is **not** the finalized
fusion input. Both `s42` and `s43` checkpoints and their embeddings must be loaded, or the
averaging must be documented as an explicit deviation (not recommended).

---

## 7. Compatibility matrix

| Task | Deterministic | GNN v1 | GNN v2 | Fusion | End-to-end |
|---|---|---|---|---|---|
| `task1` | **Missing estimator + preprocessing** | Present, compatible, adapter missing | Present, compatible, adapter missing | Present, compatible | **Blocked** |
| `task2` | **Missing estimator + preprocessing** | Present, compatible, adapter missing | Present, compatible, adapter missing | Present, compatible | **Blocked** |
| `task5` | **Missing estimator + preprocessing** | Present, compatible, adapter missing | Present, compatible, adapter missing | Present, compatible | **Blocked** |
| `biscope_ai_only` | **Missing estimator + preprocessing** | Present, compatible, adapter missing | Present, compatible, adapter missing | Present, compatible | **Blocked** |

Notes:
- `task1` does not require GNN v1 in the finalized candidate, but the v1 branch is still
  present and compatible.
- `task5` does not require GNN v2 in the finalized candidate, but the v2 branch is still
  present and compatible.
- The backend preflight currently also lists `gnn_v1` and `gnn_v2` artifacts for every
  task that uses them; it correctly omits unused families per task.

---

## 8. Exactness and validity risks

These risks apply to any future implementation. They are not resolved by the current
artifacts.

### 8.1 Deterministic branch

1. **Preprocessing statistics are gone.** Median/mean/scale were fitted on strict train
   rows and discarded. Recomputing them from the feature matrix would leak validation
   rows and is not allowed. The only exact source is a refit on the strict train split.
2. **Estimator is gone.** A refit with `random_state=42` is likely reproducible but not
   guaranteed across XGBoost versions, `n_jobs=-1` threading, or CPU differences.
3. **Feature extraction must be identical.** `detection/text_features.py` and
   `scripts/fingerprint_pipeline.py` must use the same GLTR GPT-2 checkpoint
   (`models/gltr/gpt2/`), tokenizer, and reference corpus as training. A missing or
   different GLTR asset silently changes the feature vector.
4. **Feature ordering.** The transform expects `preprocessor.feature_names` order minus
   `dropped_columns`; a reordered frame will produce wrong values without error.
5. **Shipped model contamination.** `models/deterministic/best_model.pkl` was selected on a
   different split; using it would contaminate the strict fusion and violates the audit
   guardrails.

### 8.2 GNN v1

1. **Graph build identity.** The raw-text graph must be built with
   `graph_spec_version="1.0.0"`, `tokenizer_version="tokenizer.v1"`,
   `spacy_model="en_core_web_sm"`, and the strict view configs
   (`config_id` `cfg_0dffde36b3bf2874` for lexical, `cfg_851f064b25fb18d7` for syntactic).
   A config drift changes node/edge structure and numeric features.
2. **POS vocabulary.** Syntactic models use a 17-entry POS embedding; the saved
   `*_pos_vocab_aug.json` must be loaded and passed to `record_to_data`. Omitting it
   collapses `pos_ids` to zero and changes the model input.
3. **Edge attributes.** GAT uses `edge_attr`; GCN uses `edge_attr[:, 0]` as `edge_weight`;
   SAGE ignores edge attributes. The `Data` object must preserve `edge_attr` exactly.
4. **Embedding cache.** BERT-tiny variants require the frozen 128-dimensional matrix
   keyed by vocabulary SHA. `task5` syntactic uses a learned 32-dimensional embedding and
   must not receive a BERT matrix.
5. **Architecture overrides.** The checkpoint `model_config` must override the base
   `configs/gnn_config.yaml`; using the base values (e.g. 64-dimensional embedding for
   `task5` syntactic) would produce a shape mismatch or a wrong model.

### 8.3 GNN v2

1. **Relation vocabulary keys.** The bundle stores strings such as `"cooccurrence::"` and
   `"self_loop::"`. `record_to_v2_data` expects tuple keys. Passing the string keys
   silently maps every relation to `0` (unknown), changing the graph.
2. **Vocabulary reconstruction.** `bundle["vocabulary_tokens"]` is a 1-based ordered list
   with padding at index 0. The reconstructed `TokenVocabulary` must preserve indices and
   the recorded SHA.
3. **Bundle root override.** `V2GraphClassifier` reads the frozen BERT cache from
   `config["graph"]["bundle_root"] / "bert_static"`. The default config points at
   `mvgr-ai-gnn-v2/data/bundles`; the fusion outer cache is at
   `reports/fusion/generated/bundles/v2/outer/bert_static`. The adapter must override the
   root or the cache lookup will miss.
4. **Disabled modalities.** Context, POS, relation, and position are disabled in every v2
   finalist. The online adapter may pass `contextual=None`; the model ignores the
   `context` tensor. Enabling any of these would invalidate the checkpoint.
5. **Graph modification.** All finalists use `graph_mod="base"`. Other bundle variants
   (`semantic`, `longdist`, `relspecific`, `position`) are not the finalized input.

### 8.4 Fusion and runtime

1. **Threshold direction.** All probabilities are positive-class probabilities; the label
   is `1` when `p_fused >= threshold`. Reversing the class direction inverts every task.
2. **Stack input.** `task5` coefficients apply to probabilities, not logits. Applying
   `sigmoid` to the family probabilities first, or to the coefficients, changes the result.
3. **Seed/view averaging.** Using one seed or one view is not the finalized input.
4. **CPU determinism.** Inference is CPU-only; no CUDA path is configured. Thread count
   may affect floating-point reproducibility but not the expected label for normal inputs.
5. **No calibration step.** The finalized pipeline has no post-hoc calibration. Adding one
   would change the thresholds and is out of scope.

---

## 9. Recommended sequence and complexity

The sequence below is ordered by dependency. It assumes the goal is **exact** replication
of the finalized fusion, not a new model.

| Step | Work | Blocking? | Estimated effort |
|---|---|---|---|
| 1 | Record a frozen manifest: SHA-256 of every checkpoint, bundle, vocabulary, embedding cache, and metric file; confirm the dataset SHA `736a7e…57ad9`. | No | 0.5 day |
| 2 | Obtain or authorize a strict-split deterministic refit persisted as a `DetectorBundle` (estimator + `Preprocessor` arrays + feature names), or obtain the original fitted estimator from the artifact owner. | **Yes** | 2–3 days + authorization |
| 3 | Implement the deterministic raw-text adapter: `extract_features_for_text` → exact feature ordering → `Preprocessor.transform` → `predict_proba` positive class. Verify against the saved strict predictions. | **Yes** | 2–3 days |
| 4 | Implement the GNN v1 adapter: raw text → `build_graph` → `record_to_data` (token + POS vocab, `feature_mode="aug"`) → `build_model` with checkpoint overrides → `sigmoid`. Verify per-view probabilities against the saved predictions. | No (parallel after 1) | 2–4 days |
| 5 | Implement the GNN v2 adapter: raw text → `build_graph` → bundle vocabulary/relation normalization → `record_to_v2_data` → `V2GraphClassifier` with `bundle_root` override → `sigmoid`. Verify per-view probabilities. | No (parallel after 1) | 2–4 days |
| 6 | Implement fusion exactly as Section 6.2, including seed/view averaging and the `task5` stack. Verify fused probabilities against `fusion_final_validation.json` rows. | No | 0.5–1 day |
| 7 | Add end-to-end verification: score the strict validation rows (or a held-out subset) and compare labels/probabilities to the saved predictions; publish the comparison report. | No | 1–2 days |
| 8 | Only after 2–7 pass: open the backend gate, add a human-readable readiness note, and update the integration report. | **Yes** | 0.5 day |

**Total engineering effort:** roughly **8–15 working days**, plus the time required to
authorize and perform the deterministic refit.

**Complexity labels:**

- Deterministic refit + adapter: **Medium** (authorization-sensitive; preprocessing is the
  hard part).
- GNN v1 adapter: **Medium** (multiple architecture overrides, POS/edge handling).
- GNN v2 adapter: **Medium–High** (relation vocabulary normalization, bundle-root
  override, frozen embedding reconstruction).
- Fusion: **Low** (arithmetic is fully specified).
- End-to-end verification: **Medium** (requires saved predictions and a strict split).

---

## 10. Guardrails honoured and still in force

- No real inference, retraining, tuning, or calibration was performed.
- No checkpoint, bundle, vocabulary, embedding cache, fusion weight, coefficient,
  intercept, threshold, dataset, or validation result was modified.
- `MVGR_ENABLE_INFERENCE` remains `0`.
- No commit or push.
- The incompatible `models/deterministic/best_model.pkl` was not substituted.
- No endpoint can return `status="ok"` without a real model result.
- **Phase 5 remains DO NOT FREEZE.**
- **Phase 6 remains BLOCKED_PENDING_HUMAN_REVIEW.**
- The quoted sentence `"Results are based on strict connected-component validation."`
  remains **unresolved**.
- No human decision or remediation authorization exists.

---

## 11. Bottom line

**Real online inference is not ready.** The GNN v1/v2 branches and the fusion rule are
fully specified and their artifacts are internally consistent, so they are reconstructible
once adapters exist. The strict-split deterministic branch is **not** reconstructible
without a retrain because both the fitted estimator and the train-only preprocessing
statistics were never persisted. Because the deterministic branch is part of every
finalized fusion candidate, every task remains unavailable.

The correct next action is a human decision on how to obtain the deterministic branch
(authorized strict-split refit persisted as a `DetectorBundle`, or delivery of the original
fitted estimator and preprocessing statistics), followed by the adapter work in Section 9.
Until then, `/api/predict` must continue to return `status="unavailable"` with the exact
missing pieces.
