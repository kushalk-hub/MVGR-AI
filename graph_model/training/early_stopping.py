"""Validation-based early stopping (maximize macro-F1)."""

from __future__ import annotations


class EarlyStopping:
    def __init__(self, patience: int, min_delta: float = 0.0) -> None:
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_metric = float("-inf")
        self.num_bad_epochs = 0

    def step(self, metric: float) -> tuple[bool, bool]:
        """Return (is_new_best, should_stop)."""
        if metric > self.best_metric + self.min_delta:
            self.best_metric = float(metric)
            self.num_bad_epochs = 0
            return True, False
        self.num_bad_epochs += 1
        return False, self.num_bad_epochs >= self.patience
