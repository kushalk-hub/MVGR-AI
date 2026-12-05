"""CPU-only trainer for GNN v2 with AdamW, warmup+cosine LR and correct focal loss."""

from __future__ import annotations

import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch_geometric.data import Batch

from graph_model.evaluation.metrics import compute_metrics
from graph_model.training.checkpoint import save_checkpoint
from graph_model.training.early_stopping import EarlyStopping
from gnn_v2.models import V2GraphClassifier


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def collate_labeled(batch: list[tuple[Any, float]]) -> tuple[Batch, torch.Tensor]:
    graphs, labels = zip(*batch)
    return Batch.from_data_list(list(graphs)), torch.tensor(labels, dtype=torch.float32)


class LabeledDataset(torch.utils.data.Dataset):
    """Graphs and labels stay in parallel arrays; labels never enter ``Data``."""

    def __init__(self, graphs: dict[str, Any], ids: list[str], labels: dict[str, int]) -> None:
        self.items = [
            (graphs[sample_id], float(labels[sample_id]))
            for sample_id in ids if sample_id in graphs and sample_id in labels
        ]
        if len(self.items) != len(ids):
            raise ValueError("missing graph or label for a split sample_id")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[Any, float]:
        return self.items[index]


def make_loader(
    graphs: dict[str, Any], ids: list[str], labels: dict[str, int],
    *, batch_size: int, shuffle: bool,
) -> DataLoader:
    return DataLoader(
        LabeledDataset(graphs, ids, labels), batch_size=batch_size,
        shuffle=shuffle, num_workers=0, collate_fn=collate_labeled,
    )


def binary_loss(
    logits: torch.Tensor, targets: torch.Tensor,
    pos_weight: torch.Tensor | None, train_cfg: dict[str, Any],
) -> torch.Tensor:
    smoothing = float(train_cfg.get("label_smoothing", 0.0))
    if smoothing:
        targets = targets * (1.0 - smoothing) + 0.5 * smoothing
    bce = F.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pos_weight, reduction="none"
    )
    if str(train_cfg.get("loss_type", "bce")) == "focal":
        # Standard focal weight (1 - p_t)^gamma -- NOT exp(-bce)^gamma, which
        # inverts the weighting and collapses training (fixed in GNN v1 too).
        probabilities = torch.sigmoid(logits)
        p_t = probabilities * targets + (1.0 - probabilities) * (1.0 - targets)
        weight = (1.0 - p_t).pow(float(train_cfg.get("focal_gamma", 2.0)))
        return (weight * bce).mean()
    return bce.mean()


def _lr_lambda(step: int, total_steps: int, warmup_steps: int) -> float:
    if warmup_steps and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    denom = max(total_steps - warmup_steps, 1)
    progress = min(float(step - warmup_steps) / denom, 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def _predict(model: Any, loader: DataLoader, device: torch.device,
             threshold: float) -> tuple[dict[str, Any], list[str], list[float], list[int]]:
    model.eval()
    probabilities: list[float] = []
    truths: list[int] = []
    sample_ids: list[str] = []
    for batch, labels in loader:
        batch = batch.to(device)
        probabilities.extend(torch.sigmoid(model(batch)).cpu().numpy().tolist())
        truths.extend(labels.numpy().tolist())
        sample_ids.extend(batch.sample_id)
    return compute_metrics(truths, probabilities, threshold=threshold), sample_ids, probabilities, truths


@torch.no_grad()
def _val_loss(model: Any, loader: DataLoader, criterion: Any, device: torch.device) -> float:
    model.eval()
    total, count = 0.0, 0
    for batch, labels in loader:
        batch, labels = batch.to(device), labels.to(device)
        total += float(criterion(model(batch), labels).item()) * labels.size(0)
        count += int(labels.size(0))
    return total / max(count, 1)


def train_model_v2(
    *,
    config: dict[str, Any],
    bundle: dict[str, Any],
    cohort: Any,
    split: dict[str, Any],
    run_id: str,
    seed: int,
    model_kwargs: dict[str, Any],
    train_kwargs: dict[str, Any] | None = None,
    epochs: int | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Train one model; select best epoch on validation; persist all artifacts.

    The returned record contains no per-sample arrays; probabilities are saved
    to a label-free prediction file for downstream ensembling.
    """
    device = torch.device("cpu")
    set_seed(int(seed))
    torch.set_num_threads(int(config["execution"].get("num_threads", 4)))
    train_cfg = dict(config["training"])
    train_cfg.update(train_kwargs or {})
    labels = cohort.labels
    train_loader = make_loader(
        bundle["graphs"], split["train_ids"], labels,
        batch_size=int(train_cfg["batch_size"]), shuffle=True,
    )
    val_loader = make_loader(
        bundle["graphs"], split["validation_ids"], labels,
        batch_size=int(train_cfg["batch_size"]), shuffle=False,
    )
    model = V2GraphClassifier(bundle=bundle, config=config, **model_kwargs).to(device)

    counts = split["train_class_counts"]
    positive = int(counts.get("1", 0))
    negative = int(counts.get("0", 0))
    pos_weight = (
        torch.tensor([negative / max(positive, 1)], dtype=torch.float32, device=device)
        if str(train_cfg.get("pos_weight", "balanced")) == "balanced" else None
    )
    criterion = lambda logits, targets: binary_loss(logits, targets, pos_weight, train_cfg)

    optimizer_name = str(train_cfg.get("optimizer", "adamw")).lower()
    optimizer_cls = torch.optim.AdamW if optimizer_name == "adamw" else torch.optim.Adam
    optimizer = optimizer_cls(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    n_epochs = int(epochs or train_cfg["epochs"])
    total_steps = max(len(train_loader) * n_epochs, 1)
    warmup_steps = int(round(float(train_cfg.get("warmup_ratio", 0.0)) * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: _lr_lambda(step, total_steps, warmup_steps),
    )
    stopper = EarlyStopping(
        int(train_cfg["early_stopping_patience"]), float(train_cfg["min_delta"])
    )
    threshold = float(train_cfg["threshold"])

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_f1_macro": []}
    best_state: dict[str, Any] | None = None
    best_metrics: dict[str, Any] | None = None
    best_epoch = 0
    best_metric = float("-inf")
    stopped_early = False
    started = time.perf_counter()

    for epoch in range(1, n_epochs + 1):
        model.train()
        total_loss, count = 0.0, 0
        for batch, targets in train_loader:
            batch, targets = batch.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(train_cfg.get("max_grad_norm", 5.0))
            )
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item()) * targets.size(0)
            count += int(targets.size(0))
        metrics, _, _, _ = _predict(model, val_loader, device, threshold)
        val_loss = _val_loss(model, val_loader, criterion, device)
        history["train_loss"].append(total_loss / max(count, 1))
        history["val_loss"].append(val_loss)
        history["val_f1_macro"].append(metrics["f1_macro"])
        improved, should_stop = stopper.step(metrics["f1_macro"])
        if improved:
            best_metric = metrics["f1_macro"]
            best_epoch = epoch
            best_metrics = metrics
            best_state = copy.deepcopy(model.state_dict())
        if should_stop:
            stopped_early = True
            break

    if best_state is None or best_metrics is None:
        raise RuntimeError(f"{run_id}: no best epoch recorded")
    training_seconds = time.perf_counter() - started
    model.load_state_dict(best_state)
    inference_started = time.perf_counter()
    best_metrics, sample_ids, probabilities, _ = _predict(model, val_loader, device, threshold)
    inference_seconds = time.perf_counter() - inference_started
    best_metrics["val_loss"] = float(history["val_loss"][best_epoch - 1])

    checkpoint: dict[str, Any] | None = None
    history_path: str | None = None
    prediction_path: str | None = None
    if persist:
        checkpoint_path = Path(config["output"]["checkpoints"]) / f"{run_id}.pt"
        metadata = {
            "run_id": run_id,
            "architecture": model_kwargs["architecture"],
            "view": bundle["view"],
            "track": bundle["track"],
            "graph_mod": bundle["graph_mod"],
            "model_kwargs": model_kwargs,
            "training_config": train_cfg,
            "dataset_sha256": config["dataset"]["sha256"],
            "vocabulary_sha256": bundle["vocabulary_sha256"],
            "seed": int(seed),
            "device": "cpu",
            "best_epoch": best_epoch,
            "best_validation_f1_macro": best_metric,
            "class_names": list(cohort.spec.class_names),
        }
        checkpoint = save_checkpoint(
            checkpoint_path, model=model, optimizer=optimizer,
            epoch=best_epoch, metadata=metadata,
        )
        history_file = Path(config["output"]["metrics"]) / f"{run_id}_history.json"
        history_file.parent.mkdir(parents=True, exist_ok=True)
        history_file.write_text(json.dumps({
            **history, "best_epoch": best_epoch, "epochs_completed": len(history["train_loss"]),
            "stopped_early": stopped_early,
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        history_path = str(history_file)
        prediction_file = Path(config["output"]["predictions"]) / f"{run_id}_validation.jsonl"
        prediction_file.parent.mkdir(parents=True, exist_ok=True)
        with prediction_file.open("w", encoding="utf-8") as handle:
            for sample_id, probability in zip(sample_ids, probabilities):
                handle.write(json.dumps({
                    "sample_id": sample_id, "probability": float(probability)
                }) + "\n")
        prediction_path = str(prediction_file)

    record: dict[str, Any] = {
        "run_id": run_id,
        "experiment": run_id.split("_")[0] if "_" in run_id else "unknown",
        "track": bundle["track"],
        "view": bundle["view"],
        "graph_mod": bundle["graph_mod"],
        "architecture": model_kwargs["architecture"],
        "aggregator": model_kwargs.get("sage_aggregator", "n/a"),
        "pooling": model_kwargs.get("pooling", config["model"]["default_pooling"]),
        "node_features": {
            "embedding_source": model_kwargs.get("embedding_source", "learned"),
            "context": bool(model_kwargs.get("context_enabled", False)),
            "pos": bool(model_kwargs.get("pos_enabled", True)) and int(bundle["pos_vocab_size"]) > 1,
            "dep_rel": bool(model_kwargs.get("rel_enabled", False)),
            "position_bucket": bool(model_kwargs.get("position_enabled", False)),
            "numeric": list(bundle["numeric_features"]),
        },
        "hidden_dim": model_kwargs.get("hidden_dim", config["model"]["hidden_dim"]),
        "layers": model_kwargs.get("layers", config["model"]["layers"]),
        "attention_heads": model_kwargs.get("heads", config["model"]["gat_heads"]),
        "dropout": model_kwargs.get("dropout", config["model"]["dropout"]),
        "residual": model_kwargs.get("residual", config["model"]["residual"]),
        "layer_norm": model_kwargs.get("layer_norm", config["model"]["layer_norm"]),
        "optimizer": optimizer_name,
        "learning_rate": float(train_cfg["learning_rate"]),
        "weight_decay": float(train_cfg.get("weight_decay", 0.0)),
        "warmup_ratio": float(train_cfg.get("warmup_ratio", 0.0)),
        "schedule": str(train_cfg.get("schedule", "cosine")),
        "loss_type": str(train_cfg.get("loss_type", "bce")),
        "label_smoothing": float(train_cfg.get("label_smoothing", 0.0)),
        "seed": int(seed),
        "device": "cpu",
        "n_train": len(train_loader.dataset),
        "n_val": len(val_loader.dataset),
        "vocabulary_size": int(bundle["vocabulary_size"]),
        "vocabulary_sha256": bundle["vocabulary_sha256"],
        "num_relations": int(bundle["num_relations"]),
        "best_epoch": best_epoch,
        "epochs_completed": len(history["train_loss"]),
        "stopped_early": stopped_early,
        "training_seconds": round(training_seconds, 3),
        "inference_seconds": round(inference_seconds, 4),
        "metrics": best_metrics,
        "checkpoint": checkpoint,
        "history_path": str(history_path),
        "prediction_path": str(prediction_path),
    }
    if not persist:
        # Used by training-side sweep / Optuna; stripped before JSONL persistence.
        record["_in_memory_predictions"] = list(zip(sample_ids, probabilities))
    return record
