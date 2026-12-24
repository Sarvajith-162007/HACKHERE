"""Classification evaluation metrics for HACKHERE Stage 2+ models."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str] | None = None,
    y_prob: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute overall and per-class classification metrics."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    labels = list(range(len(class_names))) if class_names is not None else sorted(set(y_true_arr) | set(y_pred_arr))
    target_names = list(class_names) if class_names is not None else [str(i) for i in labels]

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0))

    per_class_raw = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        name: {
            "precision": round(float(per_class_raw[name]["precision"]), 4),
            "recall": round(float(per_class_raw[name]["recall"]), 4),
            "f1": round(float(per_class_raw[name]["f1-score"]), 4),
            "support": int(per_class_raw[name]["support"]),
        }
        for name in target_names
        if name in per_class_raw
    }

    metrics: dict[str, Any] = {
        "num_samples": int(len(y_true_arr)),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true_arr, y_pred_arr, labels=labels).tolist(),
        "class_names": target_names,
    }

    if y_prob is not None and y_prob.ndim == 2 and y_prob.shape[1] >= 3:
        top3_idx = np.argsort(y_prob, axis=1)[:, -3:]
        top3_hits = sum(int(yt in row) for yt, row in zip(y_true_arr, top3_idx))
        metrics["top3_accuracy"] = round(top3_hits / max(len(y_true_arr), 1), 4)

    return metrics
