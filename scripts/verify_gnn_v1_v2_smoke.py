import json, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from backend.inference import gnn_v1, gnn_v2
from backend.inference.artifacts import PREDICTIONS

import pandas as pd

task = "task1"
view = "lexical"
seed = 42

adapter = gnn_v1.GNNV1Adapter(task, view, seed=seed)
df = pd.read_csv(REPO / "10000.csv", usecols=["sample_id", "text"])
df["sample_id"] = df["sample_id"].astype(str)
row = df[df["sample_id"] == "PADBen_exhaustive-task1_train_10390_0"]
text = str(row["text"].iloc[0])
adapter.sample_id = "PADBen_exhaustive-task1_train_10390_0"
p = adapter.probability(text)
print("v1 task1 lexical s42 prob:", p)

saved = {}
for line in (PREDICTIONS / f"gnn_v1_{view}_{task}_outer_s{seed}.jsonl").read_text().splitlines():
    r = json.loads(line)
    saved[str(r["sample_id"])] = float(r["probability"])
print("saved:", saved["PADBen_exhaustive-task1_train_10390_0"])
print("diff:", abs(p - saved["PADBen_exhaustive-task1_train_10390_0"]))

v2 = gnn_v2.GNNV2Adapter(task, view, seed=seed)
p2 = v2.probability(text)
saved2 = {}
for line in (PREDICTIONS / f"gnn_v2_{view}_{task}_outer_s{seed}.jsonl").read_text().splitlines():
    r = json.loads(line)
    saved2[str(r["sample_id"])] = float(r["probability"])
print("v2 task1 lexical s42 prob:", p2)
print("v2 saved:", saved2["PADBen_exhaustive-task1_train_10390_0"])
print("v2 diff:", abs(p2 - saved2["PADBen_exhaustive-task1_train_10390_0"]))
