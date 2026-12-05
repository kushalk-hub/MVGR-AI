# Phase 4 — final per-task model selection

Selection uses OOF macro-F1 only. The validation numbers are reported after selection, with the threshold fitted on OOF rows. Fold consistency comes from the three strict inner folds; seed consistency is limited to the seeds explicitly executed by the runner.

| task | OOF-selected candidate | rule | selected OOF macro-F1 | validation macro-F1 | validation accuracy | majority baseline | fitted parameters |
|---|---|---|---|---|---|---|---|
| task1 | deterministic+gnn_v2 | weighted | 0.9485 | 0.9620 | 0.9620 | 0.5013 | weights={"deterministic": 0.75, "gnn_v2": 0.25} |
| task2 | deterministic+gnn_v1+gnn_v2 | weighted | 0.9223 | 0.9285 | 0.9299 | 0.5640 | weights={"deterministic": 0.5, "gnn_v1": 0.25, "gnn_v2": 0.25} |
| task5 | deterministic+gnn_v1 | stack | 0.9397 | 0.9122 | 0.9829 | 0.9445 | coef={"deterministic": 7.36564189298425, "gnn_v1": 2.62483983419649}, intercept=-4.7578 |
| biscope_ai_only | deterministic+gnn_v1+gnn_v2 | weighted | 0.8087 | 0.8262 | 0.8263 | 0.5193 | weights={"deterministic": 0.3, "gnn_v1": 0.55, "gnn_v2": 0.15} |

## Consistency across folds and seeds

Each row below refits the OOF-selected fusion rule independently for one seed; `OOF fold macro-F1` is the per-fold spread of that rule at its OOF-fitted threshold. Detailed per-fold results for the individual base models are in `generated/metrics/task1_task2_consistency.json` and `generated/metrics/biscope_diagnostics.json`.

| task | seed | candidate | rule | OOF threshold | validation macro-F1 | validation accuracy | OOF fold macro-F1 |
|---|---|---|---|---|---|---|---|
| biscope_ai_only | 42 | deterministic+gnn_v1+gnn_v2 | weighted | 0.4700 | 0.8300 | 0.8301 | [0.8320256835822897, 0.7886713520749666, 0.8077356145353514] |
| task1 | 42 | deterministic+gnn_v2 | weighted | 0.5000 | 0.9620 | 0.9620 | [0.9452266660964823, 0.9470606736432778, 0.9531636465697195] |
| task2 | 42 | deterministic+gnn_v1+gnn_v2 | weighted | 0.5000 | 0.9251 | 0.9268 | [0.9062736205593349, 0.9397120512658361, 0.9161276595744681] |
| task5 | 42 | deterministic+gnn_v1 | stack | 0.8500 | 0.9122 | 0.9829 | [0.9633635318206042, 0.924350832060455, 0.9288034188034189] |
| biscope_ai_only | 43 | deterministic+gnn_v1+gnn_v2 | weighted | 0.5000 | 0.8224 | 0.8224 | [0.8089240824534942, 0.80195322700258, 0.7976878612716763] |
| task1 | 43 | deterministic+gnn_v2 | weighted | 0.5000 | 0.9620 | 0.9620 | [0.9414491947927914, 0.9451725308697129, 0.9531636465697195] |
| task2 | 43 | deterministic+gnn_v1+gnn_v2 | weighted | 0.5000 | 0.9316 | 0.9329 | [0.9156462585034013, 0.944199023482911, 0.9091977057563403] |
| task5 | 43 | deterministic+gnn_v1 | stack | 0.8300 | 0.9122 | 0.9829 | [0.9633635318206042, 0.9319939293199393, 0.933284097831302] |

Macro-F1 spread across the evaluated seeds:

- task1: min=0.9620, max=0.9620, mean=0.9620, std=0.0000
- task2: min=0.9251, max=0.9316, mean=0.9283, std=0.0032
- task5: min=0.9122, max=0.9122, mean=0.9122, std=0.0000
- biscope_ai_only: min=0.8224, max=0.8300, mean=0.8262, std=0.0038

## Test split

The test partition is empty in every manifest. No test label or test prediction is present in this branch.

