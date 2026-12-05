# Phase 2 — task-specific investigation

## Task 1: is GNN v2 consistently better?

Per-fold OOF macro-F1 (inner folds of the strict outer train). A consistent improvement requires v2 to win in most folds and by a stable margin.

| model | view | seed | fold0 macro-F1 | fold1 macro-F1 | fold2 macro-F1 | mean | fold std |
|---|---|---|---|---|---|---|---|
| deterministic | combined | 42 | 0.9377 | 0.9433 | 0.9513 | 0.9441 | 0.0056 |
| deterministic | combined | 43 | 0.9377 | 0.9433 | 0.9513 | 0.9441 | 0.0056 |
| gnn_v1 | lexical | 42 | 0.7469 | 0.7278 | 0.7026 | 0.7258 | 0.0181 |
| gnn_v1 | lexical | 43 | 0.7591 | 0.7201 | 0.7256 | 0.7349 | 0.0172 |
| gnn_v1 | syntactic | 42 | 0.7440 | 0.6924 | 0.7133 | 0.7166 | 0.0212 |
| gnn_v1 | syntactic | 43 | 0.7565 | 0.6933 | 0.7287 | 0.7262 | 0.0259 |
| gnn_v2 | lexical | 42 | 0.7471 | 0.7408 | 0.7187 | 0.7355 | 0.0122 |
| gnn_v2 | lexical | 43 | 0.7499 | 0.7391 | 0.7320 | 0.7403 | 0.0074 |
| gnn_v2 | syntactic | 42 | 0.7407 | 0.6975 | 0.7000 | 0.7127 | 0.0198 |
| gnn_v2 | syntactic | 43 | 0.7372 | 0.7108 | 0.6799 | 0.7093 | 0.0234 |

- `deterministic` (combined): seed mean macro-F1 min=0.9441, max=0.9441, mean=0.9441, std=0.0000
- `gnn_v1` (lexical): seed mean macro-F1 min=0.7258, max=0.7349, mean=0.7303, std=0.0046
- `gnn_v1` (syntactic): seed mean macro-F1 min=0.7166, max=0.7262, mean=0.7214, std=0.0048
- `gnn_v2` (lexical): seed mean macro-F1 min=0.7355, max=0.7403, mean=0.7379, std=0.0024
- `gnn_v2` (syntactic): seed mean macro-F1 min=0.7093, max=0.7127, mean=0.7110, std=0.0017

## Task 2: why GNN v1 wins in individual runs

| model | view | seed | fold0 macro-F1 | fold1 macro-F1 | fold2 macro-F1 | mean | fold std |
|---|---|---|---|---|---|---|---|
| deterministic | combined | 42 | 0.9063 | 0.9421 | 0.9047 | 0.9177 | 0.0173 |
| deterministic | combined | 43 | 0.9063 | 0.9421 | 0.9047 | 0.9177 | 0.0173 |
| gnn_v1 | lexical | 42 | 0.7416 | 0.7431 | 0.7526 | 0.7458 | 0.0049 |
| gnn_v1 | lexical | 43 | 0.7431 | 0.7414 | 0.7562 | 0.7469 | 0.0066 |
| gnn_v1 | syntactic | 42 | 0.7116 | 0.6223 | 0.7303 | 0.6880 | 0.0471 |
| gnn_v1 | syntactic | 43 | 0.7052 | 0.6239 | 0.7354 | 0.6882 | 0.0471 |
| gnn_v2 | lexical | 42 | 0.7682 | 0.7485 | 0.7486 | 0.7551 | 0.0092 |
| gnn_v2 | lexical | 43 | 0.7641 | 0.7460 | 0.7290 | 0.7464 | 0.0143 |
| gnn_v2 | syntactic | 42 | 0.6936 | 0.7189 | 0.7326 | 0.7150 | 0.0162 |
| gnn_v2 | syntactic | 43 | 0.7297 | 0.7249 | 0.7315 | 0.7287 | 0.0028 |

- `deterministic` (combined): seed mean macro-F1 min=0.9177, max=0.9177, mean=0.9177, std=0.0000
- `gnn_v1` (lexical): seed mean macro-F1 min=0.7458, max=0.7469, mean=0.7463, std=0.0005
- `gnn_v1` (syntactic): seed mean macro-F1 min=0.6880, max=0.6882, mean=0.6881, std=0.0001
- `gnn_v2` (lexical): seed mean macro-F1 min=0.7464, max=0.7551, mean=0.7507, std=0.0044
- `gnn_v2` (syntactic): seed mean macro-F1 min=0.7150, max=0.7287, mean=0.7219, std=0.0068

Diagnosis: the finalized v1 `embbert` runs combine frozen BERT-tiny token embeddings with augmented numeric/edge features; v2 uses the same frozen encoder but learns a heavier relational head. The OOF table shows whether v1's individual-run lead survives refitting on other folds.

## Task 5: severe imbalance

Majority-class baseline on the full cohort: 0.9445. Minority class = label 0 (human_original, n=196); majority class = label 1 (deep_ai_paraphrase, n=3333). Accuracy alone is misleading; macro-F1 and minority recall are primary.

`pos_weight = (n_negative / n_positive) * multiplier; label 1 is the majority, so multiplier < 1 upweights the minority class`

| variant | pos weight | macro-F1 @0.5 | minority recall @0.5 | majority recall @0.5 | OOF-tuned threshold | tuned macro-F1 | minority recall @tuned | majority recall @tuned | Platt macro-F1 | isotonic macro-F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| balanced_pos_weight | 0.0581 | 0.7005 | 0.5478 | 0.9453 | 0.3900 | 0.7056 | 0.4713 | 0.9622 | 0.6509 | 0.6128 |
| balanced_sampling | n/a | 0.7030 | 0.6242 | 0.9329 | 0.0900 | 0.7317 | 0.4650 | 0.9749 | 0.6552 | 0.6465 |
| majority_focus_2x | 0.1163 | 0.7312 | 0.5223 | 0.9652 | 0.5000 | 0.7312 | 0.5223 | 0.9652 | 0.6172 | 0.6332 |
| majority_focus_4x | 0.2325 | 0.7163 | 0.4140 | 0.9775 | 0.5200 | 0.7183 | 0.4268 | 0.9760 | 0.6604 | 0.6432 |
| minority_focus_2x | 0.0291 | 0.6447 | 0.6051 | 0.8947 | 0.1500 | 0.6894 | 0.4076 | 0.9667 | 0.5628 | 0.6098 |
| minority_focus_2x_plus_sampling | 0.0291 | 0.5876 | 0.7516 | 0.8010 | 0.0500 | 0.6251 | 0.6497 | 0.8666 | 0.4857 | 0.5594 |
| minority_focus_4x | 0.0145 | 0.5889 | 0.7261 | 0.8085 | 0.1100 | 0.6780 | 0.4650 | 0.9487 | 0.4980 | 0.5037 |

All calibration numbers are cross-fitted on OOF probabilities. The threshold sweep maximizes OOF macro-F1 subject to at least 0.80 recall on the actual majority class (label 1 here), so an apparent macro-F1 gain cannot come only from giving up the dominant class. Compare the minority recall column at 0.5 and at the tuned threshold to see the imbalance trade-off.

## BiScope: why GNN v1 outperforms GNN v2

| family | view | graphs | mean nodes | median nodes | mean edges | vocabulary |
|---|---|---|---|---|---|---|
| v1 | lexical | 2593 | 144.3155 | 94.0000 | 1848.7088 | 16712 |
| v1 | syntactic | 2593 | 270.3224 | 134.0000 | 256.1940 | 17610 |
| v2 | lexical | 2593 | 144.3155 | 94.0000 | 1848.7088 | 16712 |
| v2 | syntactic | 2593 | 270.3224 | 134.0000 | 256.1940 | 17610 |

| family | macro-F1 | accuracy | ROC-AUC | OOF fold macro-F1 |
|---|---|---|---|---|
| deterministic | 0.7876 | 0.7876 | 0.8726 | [0.7870078946540715, 0.7523932680899681, 0.7918449197860962] |
| gnn_v1 | 0.8125 | 0.8127 | 0.8884 | [0.7885166862317625, 0.7946879283254773, 0.7788975785989496] |
| gnn_v2 | 0.8088 | 0.8089 | 0.8851 | [0.7916024395147778, 0.7845520555816747, 0.7788975785989496] |

Mean training duration: v1=116.8391s, v2=43.3999s (v1 takes 2.6922x longer).

Conclusion on the v1 > v2 claim: under strict refit the gap is only 0.0037 macro-F1, with v1 slightly ahead on ROC-AUC and the fold ordering flipping across folds. The two families consume identical graph records (the node and edge counts above match exactly), so graph size cannot explain the original individual-run gap. The remaining differences are representation and budget: v1's `embbert` finalist uses frozen BERT-tiny token vectors plus augmented numeric/edge features and trains longer, while v2 uses a lighter relation-aware head. Frozen BERT-tiny is sufficient here — both GNN families edge out the deterministic refit (macro-F1 0.7876), so the original v1 > v2 result is best attributed to run-level variance and training budget rather than graph structure.

