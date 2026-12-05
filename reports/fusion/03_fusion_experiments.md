# Phase 3 — deterministic + GNN fusion

Fusion weights, logistic stackers and thresholds are fitted **only** on out-of-fold predictions from the strict outer train. Outer validation is used once per candidate for reporting.

## task1

| model | rule | accuracy | macro_f1 | balanced_accuracy | precision | recall | roc_auc | confusion_matrix |
|---|---|---|---|---|---|---|---|---|
| n/a | stack | 0.9620 | 0.9620 | 0.9621 | 0.9461 | 0.9797 | 0.9831 | [[187, 11], [4, 193]] |
| n/a | weighted | 0.9620 | 0.9620 | 0.9621 | 0.9417 | 0.9848 | 0.9823 | [[186, 12], [3, 194]] |
| n/a | stack | 0.9620 | 0.9620 | 0.9621 | 0.9417 | 0.9848 | 0.9838 | [[186, 12], [3, 194]] |
| n/a | weighted | 0.9620 | 0.9620 | 0.9621 | 0.9417 | 0.9848 | 0.9823 | [[186, 12], [3, 194]] |
| n/a | stack | 0.9620 | 0.9620 | 0.9621 | 0.9417 | 0.9848 | 0.9836 | [[186, 12], [3, 194]] |
| n/a | direct | 0.9595 | 0.9595 | 0.9595 | 0.9415 | 0.9797 | 0.9864 | [[186, 12], [4, 193]] |
| n/a | weighted | 0.9595 | 0.9595 | 0.9595 | 0.9415 | 0.9797 | 0.9825 | [[186, 12], [4, 193]] |
| n/a | direct | 0.7595 | 0.7595 | 0.7595 | 0.7525 | 0.7716 | 0.8374 | [[148, 50], [45, 152]] |
| n/a | direct | 0.7570 | 0.7567 | 0.7569 | 0.7730 | 0.7259 | 0.8304 | [[156, 42], [54, 143]] |

| candidate | rule | fitted weights / stack coefficients | OOF threshold |
|---|---|---|---|
| deterministic+gnn_v1 | stack | coef={"deterministic": 6.353116563765888, "gnn_v1": 0.7091530297361308}, intercept=-3.7480 | 0.4800 |
| deterministic+gnn_v2 | weighted | weights={"deterministic": 0.75, "gnn_v2": 0.25} | 0.5000 |
| deterministic+gnn_v2 | stack | coef={"deterministic": 6.339706665834263, "gnn_v2": 0.8336361482979424}, intercept=-3.7838 | 0.4400 |
| deterministic+gnn_v1+gnn_v2 | weighted | weights={"deterministic": 0.75, "gnn_v1": 0.0, "gnn_v2": 0.25} | 0.5000 |
| deterministic+gnn_v1+gnn_v2 | stack | coef={"deterministic": 6.296489324463487, "gnn_v1": 0.30139057441926553, "gnn_v2": 0.6432979463842817}, intercept=-3.8235 | 0.4400 |
| deterministic | direct | single model (no fitted fusion parameters) | 0.5000 |
| deterministic+gnn_v1 | weighted | weights={"deterministic": 0.85, "gnn_v1": 0.15} | 0.5100 |
| gnn_v2 | direct | single model (no fitted fusion parameters) | 0.5000 |
| gnn_v1 | direct | single model (no fitted fusion parameters) | 0.5000 |

## task2

| model | rule | accuracy | macro_f1 | balanced_accuracy | precision | recall | roc_auc | confusion_matrix |
|---|---|---|---|---|---|---|---|---|
| n/a | weighted | 0.9299 | 0.9285 | 0.9275 | 0.9309 | 0.9459 | 0.9602 | [[130, 13], [10, 175]] |
| n/a | weighted | 0.9238 | 0.9223 | 0.9213 | 0.9255 | 0.9405 | 0.9606 | [[129, 14], [11, 174]] |
| n/a | stack | 0.9238 | 0.9223 | 0.9213 | 0.9255 | 0.9405 | 0.9636 | [[129, 14], [11, 174]] |
| n/a | stack | 0.9238 | 0.9222 | 0.9205 | 0.9211 | 0.9459 | 0.9638 | [[128, 15], [10, 175]] |
| n/a | weighted | 0.9207 | 0.9193 | 0.9186 | 0.9251 | 0.9351 | 0.9647 | [[129, 14], [12, 173]] |
| n/a | stack | 0.9207 | 0.9193 | 0.9186 | 0.9251 | 0.9351 | 0.9641 | [[129, 14], [12, 173]] |
| n/a | direct | 0.9146 | 0.9128 | 0.9108 | 0.9110 | 0.9405 | 0.9722 | [[126, 17], [11, 174]] |
| n/a | direct | 0.7713 | 0.7647 | 0.7624 | 0.7778 | 0.8324 | 0.8505 | [[99, 44], [31, 154]] |
| n/a | direct | 0.7622 | 0.7596 | 0.7614 | 0.8023 | 0.7676 | 0.8335 | [[108, 35], [43, 142]] |

| candidate | rule | fitted weights / stack coefficients | OOF threshold |
|---|---|---|---|
| deterministic+gnn_v1+gnn_v2 | weighted | weights={"deterministic": 0.5, "gnn_v1": 0.25, "gnn_v2": 0.25} | 0.5000 |
| deterministic+gnn_v2 | weighted | weights={"deterministic": 0.55, "gnn_v2": 0.45} | 0.4900 |
| deterministic+gnn_v1+gnn_v2 | stack | coef={"deterministic": 5.38765034506755, "gnn_v1": 1.2759391189951892, "gnn_v2": 1.699288383523383}, intercept=-4.1981 | 0.5200 |
| deterministic+gnn_v1 | stack | coef={"deterministic": 5.498896406834967, "gnn_v1": 2.50891704274988}, intercept=-4.0173 | 0.5300 |
| deterministic+gnn_v1 | weighted | weights={"deterministic": 0.75, "gnn_v1": 0.25} | 0.5700 |
| deterministic+gnn_v2 | stack | coef={"deterministic": 5.4536758533758105, "gnn_v2": 2.3831202843461674}, intercept=-3.9238 | 0.5400 |
| deterministic | direct | single model (no fitted fusion parameters) | 0.5000 |
| gnn_v1 | direct | single model (no fitted fusion parameters) | 0.5000 |
| gnn_v2 | direct | single model (no fitted fusion parameters) | 0.5000 |

## task5

| model | rule | accuracy | macro_f1 | balanced_accuracy | precision | recall | roc_auc | confusion_matrix |
|---|---|---|---|---|---|---|---|---|
| n/a | weighted | 0.9829 | 0.9122 | 0.8824 | 0.9866 | 0.9955 | 0.9899 | [[30, 9], [3, 661]] |
| n/a | stack | 0.9829 | 0.9122 | 0.8824 | 0.9866 | 0.9955 | 0.9905 | [[30, 9], [3, 661]] |
| n/a | weighted | 0.9829 | 0.9122 | 0.8824 | 0.9866 | 0.9955 | 0.9834 | [[30, 9], [3, 661]] |
| n/a | stack | 0.9829 | 0.9122 | 0.8824 | 0.9866 | 0.9955 | 0.9834 | [[30, 9], [3, 661]] |
| n/a | weighted | 0.9829 | 0.9122 | 0.8824 | 0.9866 | 0.9955 | 0.9899 | [[30, 9], [3, 661]] |
| n/a | stack | 0.9829 | 0.9122 | 0.8824 | 0.9866 | 0.9955 | 0.9885 | [[30, 9], [3, 661]] |
| n/a | direct | 0.9787 | 0.8857 | 0.8439 | 0.9822 | 0.9955 | 0.9889 | [[27, 12], [3, 661]] |
| n/a | direct | 0.9175 | 0.7275 | 0.8357 | 0.9840 | 0.9277 | 0.9449 | [[29, 10], [48, 616]] |
| n/a | direct | 0.8947 | 0.6864 | 0.8115 | 0.9820 | 0.9051 | 0.9278 | [[28, 11], [63, 601]] |

| candidate | rule | fitted weights / stack coefficients | OOF threshold |
|---|---|---|---|
| deterministic+gnn_v1 | weighted | weights={"deterministic": 0.65, "gnn_v1": 0.35} | 0.6200 |
| deterministic+gnn_v1 | stack | coef={"deterministic": 7.36564189298425, "gnn_v1": 2.62483983419649}, intercept=-4.7578 | 0.8500 |
| deterministic+gnn_v2 | weighted | weights={"deterministic": 0.75, "gnn_v2": 0.25} | 0.6500 |
| deterministic+gnn_v2 | stack | coef={"deterministic": 7.274920399424307, "gnn_v2": 2.894740794223407}, intercept=-4.9308 | 0.8500 |
| deterministic+gnn_v1+gnn_v2 | weighted | weights={"deterministic": 0.65, "gnn_v1": 0.35, "gnn_v2": 0.0} | 0.6200 |
| deterministic+gnn_v1+gnn_v2 | stack | coef={"deterministic": 7.100205955861527, "gnn_v1": 1.5949225426871931, "gnn_v2": 2.2146342306277056}, intercept=-5.3407 | 0.8400 |
| deterministic | direct | single model (no fitted fusion parameters) | 0.5000 |
| gnn_v1 | direct | single model (no fitted fusion parameters) | 0.5000 |
| gnn_v2 | direct | single model (no fitted fusion parameters) | 0.5000 |

## biscope_ai_only

| model | rule | accuracy | macro_f1 | balanced_accuracy | precision | recall | roc_auc | confusion_matrix |
|---|---|---|---|---|---|---|---|---|
| n/a | weighted | 0.8263 | 0.8262 | 0.8281 | 0.8714 | 0.7807 | 0.9027 | [[218, 31], [59, 210]] |
| n/a | stack | 0.8263 | 0.8262 | 0.8282 | 0.8745 | 0.7770 | 0.9034 | [[219, 30], [60, 209]] |
| n/a | weighted | 0.8224 | 0.8223 | 0.8244 | 0.8703 | 0.7732 | 0.9007 | [[218, 31], [61, 208]] |
| n/a | stack | 0.8205 | 0.8204 | 0.8225 | 0.8697 | 0.7695 | 0.9006 | [[218, 31], [62, 207]] |
| n/a | weighted | 0.8185 | 0.8185 | 0.8196 | 0.8486 | 0.7918 | 0.9004 | [[211, 38], [56, 213]] |
| n/a | stack | 0.8185 | 0.8182 | 0.8181 | 0.8229 | 0.8290 | 0.9000 | [[201, 48], [46, 223]] |
| n/a | direct | 0.8127 | 0.8125 | 0.8154 | 0.8739 | 0.7472 | 0.8884 | [[220, 29], [68, 201]] |
| n/a | direct | 0.8089 | 0.8088 | 0.8094 | 0.8295 | 0.7955 | 0.8851 | [[205, 44], [55, 214]] |
| n/a | direct | 0.7876 | 0.7876 | 0.7881 | 0.8069 | 0.7770 | 0.8726 | [[199, 50], [60, 209]] |

| candidate | rule | fitted weights / stack coefficients | OOF threshold |
|---|---|---|---|
| deterministic+gnn_v1+gnn_v2 | weighted | weights={"deterministic": 0.3, "gnn_v1": 0.55, "gnn_v2": 0.15} | 0.5000 |
| deterministic+gnn_v1+gnn_v2 | stack | coef={"deterministic": 2.210601510205423, "gnn_v1": 2.896968726475022, "gnn_v2": 1.5892659104529396}, intercept=-3.1930 | 0.5700 |
| deterministic+gnn_v1 | weighted | weights={"deterministic": 0.35, "gnn_v1": 0.65} | 0.5100 |
| deterministic+gnn_v1 | stack | coef={"deterministic": 2.2839479079803198, "gnn_v1": 4.08393677309491}, intercept=-3.0569 | 0.5500 |
| deterministic+gnn_v2 | weighted | weights={"deterministic": 0.35, "gnn_v2": 0.65} | 0.5200 |
| deterministic+gnn_v2 | stack | coef={"deterministic": 2.4850409615692692, "gnn_v2": 3.9327982690878542}, intercept=-3.0456 | 0.5100 |
| gnn_v1 | direct | single model (no fitted fusion parameters) | 0.5000 |
| gnn_v2 | direct | single model (no fitted fusion parameters) | 0.5000 |
| deterministic | direct | single model (no fitted fusion parameters) | 0.5000 |

