# Phase 1 — identical-validation model comparison

All rows below use the strict connected-component validation split and the same `sample_id` sets. No test label is read anywhere. Deterministic rows are strict train-only refits; `deterministic_shipped` is a contaminated reference because its checkpoint was trained on a different split.

## task1 (n=395, majority baseline=0.5013)

### Fixed threshold 0.5

| model | rule | accuracy | macro_f1 | balanced_accuracy | precision | recall | roc_auc | confusion_matrix |
|---|---|---|---|---|---|---|---|---|
| deterministic | n/a | 0.9595 | 0.9595 | 0.9595 | 0.9415 | 0.9797 | 0.9864 | [[186, 12], [4, 193]] |
| gnn_v1 | n/a | 0.7570 | 0.7567 | 0.7569 | 0.7730 | 0.7259 | 0.8304 | [[156, 42], [54, 143]] |
| gnn_v2 | n/a | 0.7595 | 0.7595 | 0.7595 | 0.7525 | 0.7716 | 0.8374 | [[148, 50], [45, 152]] |
| deterministic_shipped | n/a | 0.9848 | 0.9848 | 0.9848 | 0.9751 | 0.9949 | 0.9973 | [[193, 5], [1, 196]] |

### Threshold fitted on OOF only

| model | OOF threshold | accuracy | macro-F1 | balanced accuracy | precision | recall | ROC-AUC | confusion matrix |
|---|---|---|---|---|---|---|---|---|
| deterministic | 0.3800 | 0.9544 | 0.9544 | 0.9545 | 0.9282 | 0.9848 | 0.9864 | [[183, 15], [3, 194]] |
| gnn_v1 | 0.5100 | 0.7494 | 0.7488 | 0.7493 | 0.7722 | 0.7056 | 0.8304 | [[157, 41], [58, 139]] |
| gnn_v2 | 0.4800 | 0.7620 | 0.7618 | 0.7621 | 0.7464 | 0.7919 | 0.8374 | [[145, 53], [41, 156]] |

## task2 (n=328, majority baseline=0.5640)

### Fixed threshold 0.5

| model | rule | accuracy | macro_f1 | balanced_accuracy | precision | recall | roc_auc | confusion_matrix |
|---|---|---|---|---|---|---|---|---|
| deterministic | n/a | 0.9146 | 0.9128 | 0.9108 | 0.9110 | 0.9405 | 0.9722 | [[126, 17], [11, 174]] |
| gnn_v1 | n/a | 0.7713 | 0.7647 | 0.7624 | 0.7778 | 0.8324 | 0.8505 | [[99, 44], [31, 154]] |
| gnn_v2 | n/a | 0.7622 | 0.7596 | 0.7614 | 0.8023 | 0.7676 | 0.8335 | [[108, 35], [43, 142]] |
| deterministic_shipped | n/a | 0.9756 | 0.9751 | 0.9736 | 0.9683 | 0.9892 | 0.9973 | [[137, 6], [2, 183]] |

### Threshold fitted on OOF only

| model | OOF threshold | accuracy | macro-F1 | balanced accuracy | precision | recall | ROC-AUC | confusion matrix |
|---|---|---|---|---|---|---|---|---|
| deterministic | 0.4600 | 0.9146 | 0.9128 | 0.9108 | 0.9110 | 0.9405 | 0.9722 | [[126, 17], [11, 174]] |
| gnn_v1 | 0.5600 | 0.7500 | 0.7479 | 0.7506 | 0.7977 | 0.7459 | 0.8505 | [[108, 35], [47, 138]] |
| gnn_v2 | 0.4500 | 0.7622 | 0.7565 | 0.7551 | 0.7772 | 0.8108 | 0.8335 | [[100, 43], [35, 150]] |

## task5 (n=703, majority baseline=0.9445)

### Fixed threshold 0.5

| model | rule | accuracy | macro_f1 | balanced_accuracy | precision | recall | roc_auc | confusion_matrix |
|---|---|---|---|---|---|---|---|---|
| deterministic | n/a | 0.9787 | 0.8857 | 0.8439 | 0.9822 | 0.9955 | 0.9889 | [[27, 12], [3, 661]] |
| gnn_v1 | n/a | 0.9175 | 0.7275 | 0.8357 | 0.9840 | 0.9277 | 0.9449 | [[29, 10], [48, 616]] |
| gnn_v2 | n/a | 0.8947 | 0.6864 | 0.8115 | 0.9820 | 0.9051 | 0.9278 | [[28, 11], [63, 601]] |
| deterministic_shipped | n/a | 0.9986 | 0.9931 | 0.9872 | 0.9985 | 1.0000 | 0.9992 | [[38, 1], [0, 664]] |

### Threshold fitted on OOF only

| model | OOF threshold | accuracy | macro-F1 | balanced accuracy | precision | recall | ROC-AUC | confusion matrix |
|---|---|---|---|---|---|---|---|---|
| deterministic | 0.6200 | 0.9815 | 0.9036 | 0.8695 | 0.9851 | 0.9955 | 0.9889 | [[29, 10], [3, 661]] |
| gnn_v1 | 0.4100 | 0.9417 | 0.7375 | 0.7519 | 0.9727 | 0.9654 | 0.9449 | [[21, 18], [23, 641]] |
| gnn_v2 | 0.4500 | 0.9275 | 0.7229 | 0.7806 | 0.9767 | 0.9458 | 0.9278 | [[24, 15], [36, 628]] |

## biscope_ai_only (n=518, majority baseline=0.5193)

### Fixed threshold 0.5

| model | rule | accuracy | macro_f1 | balanced_accuracy | precision | recall | roc_auc | confusion_matrix |
|---|---|---|---|---|---|---|---|---|
| deterministic | n/a | 0.7876 | 0.7876 | 0.7881 | 0.8069 | 0.7770 | 0.8726 | [[199, 50], [60, 209]] |
| gnn_v1 | n/a | 0.8127 | 0.8125 | 0.8154 | 0.8739 | 0.7472 | 0.8884 | [[220, 29], [68, 201]] |
| gnn_v2 | n/a | 0.8089 | 0.8088 | 0.8094 | 0.8295 | 0.7955 | 0.8851 | [[205, 44], [55, 214]] |
| deterministic_shipped | n/a | 0.5174 | 0.3410 | 0.4981 | 0.5184 | 0.9963 | 0.5616 | [[0, 249], [1, 268]] |

### Threshold fitted on OOF only

| model | OOF threshold | accuracy | macro-F1 | balanced accuracy | precision | recall | ROC-AUC | confusion matrix |
|---|---|---|---|---|---|---|---|---|
| deterministic | 0.5600 | 0.7896 | 0.7896 | 0.7907 | 0.8200 | 0.7621 | 0.8726 | [[204, 45], [64, 205]] |
| gnn_v1 | 0.4800 | 0.8069 | 0.8068 | 0.8092 | 0.8596 | 0.7509 | 0.8884 | [[216, 33], [67, 202]] |
| gnn_v2 | 0.5100 | 0.8108 | 0.8108 | 0.8117 | 0.8379 | 0.7881 | 0.8851 | [[208, 41], [57, 212]] |

