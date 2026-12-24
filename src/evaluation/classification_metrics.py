"""Classification and open-set unknown-rejection evaluation metrics."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred_or_probs: Sequence[int] | np.ndarray,
    class_names: Sequence[str] | None = None,
    out_dir: Path | None = None,
    prefix: str = "test",
    y_prob: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute overall and per-class classification metrics.

    Supports both:
    - ``compute_classification_metrics(y_true, y_probs_2d, class_names, out_dir, prefix)``
      (writes per-class CSV & confusion matrix PNG when ``out_dir`` is provided)
    - ``compute_classification_metrics(y_true, y_pred_1d, class_names=..., y_prob=...)``
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    second = np.asarray(y_pred_or_probs)

    if second.ndim == 2:
        probs_2d = second
        y_pred_arr = np.argmax(probs_2d, axis=1)
    else:
        y_pred_arr = second.astype(np.int64, copy=False)
        probs_2d = y_prob

    labels = (
        list(range(len(class_names)))
        if class_names is not None
        else sorted(set(y_true_arr.tolist()) | set(y_pred_arr.tolist()))
    )
    target_names = list(class_names) if class_names is not None else [str(i) for i in labels]

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0))
    p_mac, r_mac, _, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0
    )
    p_wt, r_wt, _, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0
    )

    rep_dict = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)

    top3_acc: float | None = None
    if probs_2d is not None and probs_2d.ndim == 2 and probs_2d.shape[1] >= 1:
        k = min(3, probs_2d.shape[1])
        top_k_idx = np.argsort(probs_2d, axis=1)[:, -k:]
        top3_acc = round(sum(int(yt in row) for yt, row in zip(y_true_arr, top_k_idx)) / max(len(y_true_arr), 1), 4)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        per_class_rows = [
            {
                "class_name": cname,
                "precision": round(float(rep_dict.get(cname, {}).get("precision", 0.0)), 4),
                "recall": round(float(rep_dict.get(cname, {}).get("recall", 0.0)), 4),
                "f1_score": round(float(rep_dict.get(cname, {}).get("f1-score", 0.0)), 4),
                "support": int(rep_dict.get(cname, {}).get("support", 0)),
            }
            for cname in target_names
        ]
        per_cls_csv = out_dir / f"{prefix}_per_class_metrics.csv"
        with per_cls_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["class_name", "precision", "recall", "f1_score", "support"])
            w.writeheader()
            w.writerows(per_class_rows)

        fig_sz = max(6, min(14, len(target_names) * 0.55 + 2))
        fig, ax = plt.subplots(figsize=(fig_sz, fig_sz))
        im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(len(target_names)))
        ax.set_yticks(range(len(target_names)))
        short_names = [n.replace("_", " ")[:18] for n in target_names]
        ax.set_xticklabels(short_names, rotation=60, ha="right", fontsize=8)
        ax.set_yticklabels(short_names, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{prefix.upper()} Confusion Matrix (Top-1: {acc*100:.1f}%, Macro F1: {macro_f1*100:.1f}%)")
        plt.tight_layout()
        cm_path = out_dir / f"{prefix}_confusion_matrix.png"
        fig.savefig(cm_path, dpi=150)
        plt.close(fig)

        return {
            "samples": int(len(y_true_arr)),
            "num_classes": int(len(target_names)),
            "top1_accuracy": round(acc, 4),
            "top3_accuracy": top3_acc if top3_acc is not None else round(acc, 4),
            "macro_precision": round(float(p_mac), 4),
            "macro_recall": round(float(r_mac), 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_precision": round(float(p_wt), 4),
            "weighted_recall": round(float(r_wt), 4),
            "weighted_f1": round(weighted_f1, 4),
            "per_class_csv": str(per_cls_csv.name),
            "confusion_matrix_png": str(cm_path.name),
        }

    per_class = {
        name: {
            "precision": round(float(rep_dict[name]["precision"]), 4),
            "recall": round(float(rep_dict[name]["recall"]), 4),
            "f1": round(float(rep_dict[name]["f1-score"]), 4),
            "support": int(rep_dict[name]["support"]),
        }
        for name in target_names
        if name in rep_dict
    }
    metrics: dict[str, Any] = {
        "num_samples": int(len(y_true_arr)),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_names": target_names,
    }
    if probs_2d is not None and probs_2d.ndim == 2 and probs_2d.shape[1] >= 3 and top3_acc is not None:
        metrics["top3_accuracy"] = top3_acc
    return metrics


def compute_open_set_metrics(
    known_max_probs: np.ndarray,
    unknown_max_probs: np.ndarray,
) -> dict[str, Any]:
    """Evaluate unknown-species rejection via Max Softmax Probability (MSP)."""
    if len(known_max_probs) == 0 or len(unknown_max_probs) == 0:
        return {"available": False}
    y_bin = np.concatenate([np.ones(len(known_max_probs)), np.zeros(len(unknown_max_probs))])
    scores = np.concatenate([known_max_probs, unknown_max_probs])
    auroc = float(roc_auc_score(y_bin, scores))
    thr_95 = float(np.quantile(known_max_probs, 0.05))
    fpr_at_95 = float(np.mean(unknown_max_probs >= thr_95))
    best_thr, best_bal = 0.5, 0.0
    for thr in np.linspace(0.15, 0.95, 81):
        tpr = float(np.mean(known_max_probs >= thr))
        tnr = float(np.mean(unknown_max_probs < thr))
        bal = 0.5 * (tpr + tnr)
        if bal > best_bal:
            best_bal = bal
            best_thr = float(thr)
    return {
        "available": True,
        "known_count": int(len(known_max_probs)),
        "unknown_count": int(len(unknown_max_probs)),
        "auroc_known_vs_unknown": round(auroc, 4),
        "known_mean_msp": round(float(np.mean(known_max_probs)), 4),
        "unknown_mean_msp": round(float(np.mean(unknown_max_probs)), 4),
        "threshold_at_95pct_known_tpr": round(thr_95, 4),
        "fpr_unknown_accepted_at_95tpr": round(fpr_at_95, 4),
        "balanced_threshold": round(best_thr, 4),
        "balanced_accuracy": round(best_bal, 4),
    }


def save_metrics_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
