"""Classification and open-set unknown-rejection evaluation metrics."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: list[int],
    y_probs: np.ndarray,
    class_names: list[str],
    out_dir: Path,
    prefix: str = "test",
) -> dict[str, Any]:
    """Compute Top-1, Top-3, Macro/Weighted P/R/F1, per-class CSV, and confusion matrix PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred = np.argmax(y_probs, axis=1)

    top1 = float(accuracy_score(y_true_arr, y_pred))
    k = min(3, y_probs.shape[1])
    top_k_idx = np.argsort(y_probs, axis=1)[:, -k:]
    top3 = float(np.mean([yt in top_k_idx[i] for i, yt in enumerate(y_true_arr)]))

    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(y_true_arr, y_pred, average="macro", zero_division=0)
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(y_true_arr, y_pred, average="weighted", zero_division=0)

    labels = list(range(len(class_names)))
    rep_dict = classification_report(
        y_true_arr, y_pred, labels=labels, target_names=class_names, output_dict=True, zero_division=0
    )

    per_class_rows = []
    for cname in class_names:
        m = rep_dict.get(cname, {})
        per_class_rows.append({
            "class_name": cname,
            "precision": round(float(m.get("precision", 0.0)), 4),
            "recall": round(float(m.get("recall", 0.0)), 4),
            "f1_score": round(float(m.get("f1-score", 0.0)), 4),
            "support": int(m.get("support", 0)),
        })
    per_cls_csv = out_dir / f"{prefix}_per_class_metrics.csv"
    with per_cls_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["class_name", "precision", "recall", "f1_score", "support"])
        w.writeheader()
        w.writerows(per_class_rows)

    # Confusion matrix PNG
    cm = confusion_matrix(y_true_arr, y_pred, labels=labels)
    fig_sz = max(6, min(14, len(class_names) * 0.55 + 2))
    fig, ax = plt.subplots(figsize=(fig_sz, fig_sz))
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    short_names = [n.replace("_", " ")[:18] for n in class_names]
    ax.set_xticklabels(short_names, rotation=60, ha="right", fontsize=8)
    ax.set_yticklabels(short_names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{prefix.upper()} Confusion Matrix (Top-1: {top1*100:.1f}%, Macro F1: {f1_mac*100:.1f}%)")
    plt.tight_layout()
    cm_path = out_dir / f"{prefix}_confusion_matrix.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    summary = {
        "samples": int(len(y_true_arr)),
        "num_classes": int(len(class_names)),
        "top1_accuracy": round(top1, 4),
        "top3_accuracy": round(top3, 4),
        "macro_precision": round(float(p_mac), 4),
        "macro_recall": round(float(r_mac), 4),
        "macro_f1": round(float(f1_mac), 4),
        "weighted_precision": round(float(p_wt), 4),
        "weighted_recall": round(float(r_wt), 4),
        "weighted_f1": round(float(f1_wt), 4),
        "per_class_csv": str(per_cls_csv.name),
        "confusion_matrix_png": str(cm_path.name),
    }
    return summary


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
    # Threshold at 95% true-positive retention on known species
    thr_95 = float(np.quantile(known_max_probs, 0.05))
    fpr_at_95 = float(np.mean(unknown_max_probs >= thr_95))
    # Balanced threshold maximizing (TPR + TNR)/2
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
