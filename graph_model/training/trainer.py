"""CPU-only training loop with validation-based checkpoint selection."""

from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from graph_model.evaluation.evaluate import evaluate_loader, write_confusion_figure
from graph_model.evaluation.visualization import plot_curves
from graph_model.models.base import build_model
from graph_model.training.checkpoint import save_checkpoint
from graph_model.training.early_stopping import EarlyStopping


def _binary_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: torch.Tensor | None,
    train_cfg: dict[str, Any],
) -> torch.Tensor:
    smoothing = float(train_cfg.get("label_smoothing", 0.0))
    if smoothing:
        targets = targets * (1.0 - smoothing) + 0.5 * smoothing
    bce = F.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pos_weight, reduction="none"
    )
    if str(train_cfg.get("loss_type", "bce")) == "focal":
        # Standard focal weight (1 - p_t)^gamma, where p_t is the model's
        # probability of the target class. Using exp(-weighted_bce)^gamma here
        # inverts the weighting (it emphasizes easy examples) and collapses
        # training, so compute p_t from the sigmoid probabilities directly.
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        focal_weight = (1.0 - p_t).pow(float(train_cfg.get("focal_gamma", 2.0)))
        return (focal_weight * bce).mean()
    return bce.mean()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def current_rss_bytes() -> int | None:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:  # pragma: no cover - psutil is optional
        return None


def train_one_epoch(
    model: Any,
    loader: Any,
    optimizer: Any,
    criterion: Any,
    *,
    device: torch.device,
    max_grad_norm: float,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0
    for batch, labels in loader:
        batch = batch.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        total_loss += float(loss.item()) * labels.size(0)
        n_batches += 1
    return total_loss / max(labels_count(loader), 1) if n_batches else 0.0


def labels_count(loader: Any) -> int:
    return len(loader.dataset)


def train_model(
    *,
    config: dict[str, Any],
    model_kwargs: dict[str, Any],
    train_loader: Any,
    val_loader: Any,
    run_id: str,
    class_names: list[str],
    train_class_counts: dict[str, int],
    seed: int,
    epochs: int | None = None,
) -> dict[str, Any]:
    """Train one model, select the best epoch on validation, and persist artifacts."""
    device = torch.device("cpu")  # explicitly CPU-only; never CUDA
    set_seed(seed)
    torch.set_num_threads(int(config["execution"].get("num_threads", 4)))
    started = time.perf_counter()

    model = build_model(
        config,
        architecture=model_kwargs["architecture"],
        vocabulary_size=model_kwargs["vocabulary_size"],
        numeric_feature_count=model_kwargs.get("numeric_feature_count"),
        pos_vocab_size=int(model_kwargs.get("pos_vocab_size", 1)),
        pretrained_embeddings=model_kwargs.get("pretrained_embeddings"),
        rel_vocab_size=int(model_kwargs.get("rel_vocab_size", 1)),
    ).to(device)
    train_cfg = config["training"]
    positive = int(train_class_counts.get("1", 0))
    negative = int(train_class_counts.get("0", 0))
    if str(train_cfg.get("pos_weight", "balanced")) == "balanced" and positive > 0:
        pos_weight = torch.tensor([negative / positive], dtype=torch.float32, device=device)
    else:
        pos_weight = None
    criterion = lambda outputs, targets: _binary_loss(outputs, targets, pos_weight, train_cfg)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    stopper = EarlyStopping(int(train_cfg["early_stopping_patience"]),
                            float(train_cfg["min_delta"]))
    threshold = float(train_cfg["threshold"])
    n_epochs = int(epochs if epochs is not None else train_cfg["epochs"])

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_f1_macro": []}
    best_state: dict[str, Any] | None = None
    best_metric = float("-inf")
    best_epoch = 0
    best_metrics: dict[str, Any] | None = None
    best_ids: list[str] = []
    best_probs: list[float] = []
    best_truths: list[int] = []
    stopped_early = False

    for epoch in range(1, n_epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion,
            device=device, max_grad_norm=float(train_cfg.get("max_grad_norm", 5.0)),
        )
        metrics, ids, probs, truths = evaluate_loader(
            model, val_loader, device=device, threshold=threshold
        )
        epoch_val_loss = _compute_val_loss(model, val_loader, criterion, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(epoch_val_loss)
        history["val_f1_macro"].append(metrics["f1_macro"])
        is_best, should_stop = stopper.step(metrics["f1_macro"])
        if is_best:
            best_metric = metrics["f1_macro"]
            best_epoch = epoch
            best_metrics = metrics
            best_ids, best_probs, best_truths = ids, probs, truths
            best_state = copy.deepcopy(model.state_dict())
        if should_stop:
            stopped_early = True
            break

    if best_state is None or best_metrics is None:
        raise RuntimeError(f"{run_id}: no best epoch recorded")

    model.load_state_dict(best_state)
    best_metrics = dict(best_metrics)
    best_metrics["val_loss"] = float(history["val_loss"][best_epoch - 1])

    metadata = {
        "run_id": run_id,
        "architecture": model_kwargs["architecture"],
        "view": model_kwargs["view"],
        "track": model_kwargs["track"],
        "vocabulary_size": model_kwargs["vocabulary_size"],
        "vocabulary_sha256": model_kwargs["vocabulary_sha256"],
        "graph_build_id": model_kwargs["graph_build_id"],
        "pooling": config["model"].get("pooling", "mean"),
        "numeric_feature_count": model_kwargs.get("numeric_feature_count"),
        "pos_vocab_size": int(model_kwargs.get("pos_vocab_size", 1)),
        "use_edge_attr": bool(config["model"].get("use_edge_attr", False)),
        "embedding_source": config["model"].get("embedding_source", "learned"),
        "use_edge_rel": bool(config["model"].get("use_edge_rel", False)),
        "loss_type": config["training"].get("loss_type", "bce"),
        "label_smoothing": float(config["training"].get("label_smoothing", 0.0)),
        "dataset_sha256": config["dataset"]["sha256"],
        "seed": seed,
        "device": "cpu",
        "best_epoch": best_epoch,
        "best_validation_f1_macro": best_metric,
        "class_names": class_names,
        "model_config": config["model"],
        "training_config": config["training"],
        "stopped_early": stopped_early,
    }
    checkpoint_path = Path(config["output"]["checkpoints"]) / f"{run_id}.pt"
    checkpoint = save_checkpoint(
        checkpoint_path, model=model, optimizer=optimizer, epoch=best_epoch, metadata=metadata
    )

    history_path = Path(config["output"]["metrics"]) / f"{run_id}_history.json"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_payload = {
        **history,
        "best_epoch": best_epoch,
        "best_validation_f1_macro": best_metric,
        "stopped_early": stopped_early,
        "epochs_completed": len(history["train_loss"]),
    }
    history_path.write_text(json.dumps(history_payload, indent=2) + "\n", encoding="utf-8")
    curves_path = plot_curves(history, Path(config["output"]["figures"]) / f"{run_id}_curves.png")
    confusion_path = write_confusion_figure(
        config, run_id=run_id, class_names=class_names,
        matrix=best_metrics["confusion_matrix"],
    )

    duration = time.perf_counter() - started
    return {
        "run_id": run_id,
        "track": model_kwargs["track"],
        "view": model_kwargs["view"],
        "architecture": model_kwargs["architecture"],
        "feature_mode": model_kwargs.get("feature_mode", "base"),
        "pooling": config["model"].get("pooling", "mean"),
        "use_edge_attr": bool(config["model"].get("use_edge_attr", False)),
        "embedding_source": config["model"].get("embedding_source", "learned"),
        "use_edge_rel": bool(config["model"].get("use_edge_rel", False)),
        "loss_type": config["training"].get("loss_type", "bce"),
        "label_smoothing": float(config["training"].get("label_smoothing", 0.0)),
        "seed": seed,
        "device": "cpu",
        "n_train": len(train_loader.dataset),
        "n_val": len(val_loader.dataset),
        "positive_class_weight": float(pos_weight.item()) if pos_weight is not None else 1.0,
        "vocabulary_size": model_kwargs["vocabulary_size"],
        "best_epoch": best_epoch,
        "epochs_completed": len(history["train_loss"]),
        "stopped_early": stopped_early,
        "duration_seconds": round(duration, 3),
        "rss_bytes": current_rss_bytes(),
        "metrics": best_metrics,
        "history_path": str(history_path),
        "checkpoint": checkpoint,
        "curves_path": str(curves_path),
        "confusion_path": str(confusion_path),
        "best_sample_ids": best_ids,
        "best_probabilities": best_probs,
        "best_truths": best_truths,
    }


@torch.no_grad()
def _compute_val_loss(model: Any, loader: Any, criterion: Any, device: torch.device) -> float:
    model.eval()
    total = 0.0
    count = 0
    for batch, labels in loader:
        batch, labels = batch.to(device), labels.to(device)
        loss = criterion(model(batch), labels)
        total += float(loss.item()) * labels.size(0)
        count += int(labels.size(0))
    return total / max(count, 1)
