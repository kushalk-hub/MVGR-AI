# Executive Summary — strict deterministic + GNN fusion study

This summary consolidates the completed fusion research. It uses only strict train/validation results and out-of-fold (OOF) predictions. No test labels were read, no test predictions were produced, and no protected deterministic/GNN artifacts were modified.

## Scope and integrity

- Protocol: strict connected-component outer splits; three group-disjoint inner folds inside each outer train partition.
- Selection: per-task model, fusion rule, fusion weights/coefficients, and thresholds were chosen on OOF data only.
- Evaluation: every candidate was evaluated on the identical strict outer validation samples.
- Seeds: 42 and 43 were executed for GNN and fusion stages. Deterministic refits are seed-independent, so their canonical seed-42 predictions were reused.
- Excluded from selection: `deterministic_shipped`, which is a contaminated reference because its checkpoint was trained on a different split.
- Dataset SHA-256: `736a7ea9da1835199a640f68788596185e00931f9496b9d3c7b39eac94257ad9`.
- Verification: passed; test partitions are empty, prediction schemas are clean, and protected artifacts are unchanged.

## Headline outcome

Per-task selections use OOF macro-F1 only; validation metrics below are reported after selection.

| task | n | majority baseline | selected candidate | rule | OOF macro-F1 | validation accuracy | validation macro-F1 | balanced accuracy | precision | recall | ROC-AUC | threshold |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| task1 | 395 | 0.5013 | deterministic+gnn_v2 | weighted | 0.9485 | 0.9620 | 0.9620 | 0.9621 | 0.9417 | 0.9848 | 0.9823 | 0.5000 |
| task2 | 328 | 0.5640 | deterministic+gnn_v1+gnn_v2 | weighted | 0.9223 | 0.9299 | 0.9285 | 0.9275 | 0.9309 | 0.9459 | 0.9602 | 0.5000 |
| task5 | 703 | 0.9445 | deterministic+gnn_v1 | stack | 0.9397 | 0.9829 | 0.9122 | 0.8824 | 0.9866 | 0.9955 | 0.9905 | 0.8500 |
| biscope_ai_only | 518 | 0.5193 | deterministic+gnn_v1+gnn_v2 | weighted | 0.8087 | 0.8263 | 0.8262 | 0.8281 | 0.8714 | 0.7807 | 0.9027 | 0.5000 |

Fitted parameters for the selected rules:

- task1: weighted `{"deterministic": 0.75, "gnn_v2": 0.25}`
- task2: weighted `{"deterministic": 0.50, "gnn_v1": 0.25, "gnn_v2": 0.25}`
- task5: logistic stack coefficients `{"deterministic": 7.3656, "gnn_v1": 2.6248}`, intercept `-4.7578`
- biscope_ai_only: weighted `{"deterministic": 0.30, "gnn_v1": 0.55, "gnn_v2": 0.15}`

## Phase 1: strict single-model comparison

At fixed threshold 0.5, the strict train-only deterministic refit dominates on Tasks 1, 2, and 5, while the GNNs are stronger on BiScope.

| task | deterministic macro-F1 | GNN v1 macro-F1 | GNN v2 macro-F1 |
|---|---:|---:|---:|
| task1 | 0.9595 | 0.7567 | 0.7595 |
| task2 | 0.9128 | 0.7647 | 0.7596 |
| task5 | 0.8857 | 0.7275 | 0.6864 |
| biscope_ai_only | 0.7876 | 0.8125 | 0.8088 |

The shipped deterministic reference looked much stronger on Tasks 1, 2, and 5, but it is not comparable because of split contamination. The strict refit is the valid baseline.

## Task-specific findings

### Task 1: GNN v2 consistency

- v2 has a small lexical OOF edge over v1 in both seeds: seed 42 `0.7355` vs `0.7258`; seed 43 `0.7403` vs `0.7349` mean macro-F1.
- The deterministic refit remains far ahead (`0.9441` mean OOF macro-F1 across both seeds), so the v2 gain does not change the base-model ranking.
- Final fusion still selects `deterministic+gnn_v2`, showing that the small v2 signal is useful after weighting.

### Task 2: why v1 looked better in individual runs

- The finalized v1 `embbert` run had an individual-run advantage, but that advantage does not survive strict refitting.
- Across OOF folds and both seeds, v2 lexical is at least competitive with v1 (`0.7551/0.7464` vs `0.7458/0.7469`) and v2 syntactic is clearly stronger (`0.7150/0.7287` vs `0.6880/0.6882`).
- The final selection uses all three families, with deterministic receiving the largest weight.

### Task 5: severe imbalance

- Majority class label `1` is 94.45% of the cohort (`3333/3529`); minority class label `0` is `196` examples. Accuracy alone is misleading.
- Reporting now includes minority and majority recall at both 0.5 and the OOF-tuned threshold.
- At fixed 0.5, the strict deterministic refit reaches macro-F1 `0.8857` with minority recall `0.6923` and majority recall `0.9955`.
- Imbalance variants show the trade-off clearly: `minority_focus_2x_plus_sampling` raises minority recall to `0.7516` at 0.5 but drops majority recall to `0.8010`; at its tuned threshold `0.05`, minority recall falls to `0.6497` and majority recall is `0.8666`.
- Balanced sampling with an OOF-tuned threshold `0.09` reaches tuned macro-F1 `0.7317`, with minority recall `0.4650` and majority recall `0.9749`.
- Cross-fitted Platt and isotonic calibration did not improve macro-F1 over the best thresholded variants.
- The selected deterministic+GNN v1 stack uses an OOF threshold `0.85`; on validation it reaches macro-F1 `0.9122`, minority recall `0.7692`, and majority recall `0.9955`.

### BiScope: GNN v1 vs GNN v2

- Under strict refit, the v1-v2 gap is only `0.0037` macro-F1 (`0.8125` vs `0.8088`), with fold ordering flipping across folds.
- The two GNN families consume identical graph records: same graph count, node/edge statistics, and vocabularies.
- v1 trains `2.6922x` longer on average (`116.8391s` vs `43.3999s`).
- The original v1-v2 advantage is therefore attributed to run-level variance and training/representation budget, not graph structure.
- Final fusion selects all three families, with the largest weight on GNN v1.

## Fusion outcome

- Weighted probability averaging was tested alongside logistic regression stacking.
- Weighted averaging won on Tasks 1, 2, and BiScope; logistic stacking won on Task 5.
- Fusion improved validation macro-F1 over the best strict single refit on every task:
  - task1: `0.9620` vs `0.9595`
  - task2: `0.9285` vs `0.9128`
  - task5: `0.9122` vs `0.9036` for the OOF-tuned deterministic refit
  - biscope_ai_only: `0.8262` vs `0.8125`

## Fold and seed stability

| task | seed 42 validation macro-F1 | seed 43 validation macro-F1 | mean | std |
|---|---:|---:|---:|---:|
| task1 | 0.9620 | 0.9620 | 0.9620 | 0.0000 |
| task2 | 0.9251 | 0.9316 | 0.9283 | 0.0032 |
| task5 | 0.9122 | 0.9122 | 0.9122 | 0.0000 |
| biscope_ai_only | 0.8300 | 0.8224 | 0.8262 | 0.0038 |

The selected rules are stable across the evaluated seeds. Seed spread is zero for Tasks 1 and 5, small for Task 2 and BiScope.

## Conclusion

The strict study supports task-specific fusion rather than one global model. Deterministic features remain the strongest single family on Tasks 1, 2, and 5; GNNs add complementary signal on BiScope and provide incremental gains after fusion. The final choices are OOF-selected and validation-confirmed under a leakage-free protocol, with no test-label access and no protected artifact changes.

Detailed evidence is in `01_phase1_model_comparison.md` through `05_verification.md`, with machine-readable results under `reports/fusion/generated/metrics/`.
