"""Stage 8B: Efficient Classifier Optimization and Generalization Improvement.

Reuses cached Stage 8A embeddings and splits without modifying any Stage 1-8A artifacts.
All outputs are written to ``datasets/phase8/experiments/stage8b/``.
"""

from __future__ import annotations

import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

from src.training.phase8_multilabel_eval import (
    _aggregate_recording_level,
    _compute_multilabel_metrics,
    _extract_rf_probs,
    _load_npz_embeddings,
    _load_species_lookup,
    _load_split_xy,
)

DEFAULT_ROOT = Path(__file__).resolve().parents[2]
THRESHOLD_GRID = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80]


def select_validation_thresholds(
    Y_val: np.ndarray,
    P_val: np.ndarray,
    grid: list[float] | None = None,
) -> dict[str, dict[str, float]]:
    """Select global thresholds on validation data only under three criteria."""
    t_grid = grid or THRESHOLD_GRID
    best_macro = {"threshold": 0.5, "val_macro_f1": -1.0, "val_micro_f1": 0.0, "val_micro_p": 0.0}
    best_micro = {"threshold": 0.5, "val_macro_f1": -1.0, "val_micro_f1": -1.0, "val_micro_p": 0.0}
    candidates = []

    for t in t_grid:
        Y_hat = (P_val >= t).astype(np.int32)
        mf1 = float(f1_score(Y_val, Y_hat, average="macro", zero_division=0))
        uf1 = float(f1_score(Y_val, Y_hat, average="micro", zero_division=0))
        up = float(precision_score(Y_val, Y_hat, average="micro", zero_division=0))
        row = {"threshold": float(t), "val_macro_f1": round(mf1, 4), "val_micro_f1": round(uf1, 4), "val_micro_p": round(up, 4)}
        candidates.append(row)
        if mf1 > best_macro["val_macro_f1"]:
            best_macro = row
        if uf1 > best_micro["val_micro_f1"]:
            best_micro = row

    # Conservative: prefer val micro precision >= 0.50 with highest val macro F1;
    # fallback to highest val micro precision if none reaches 0.50.
    prec_ok = [c for c in candidates if c["val_micro_p"] >= 0.50]
    if prec_ok:
        conservative = max(prec_ok, key=lambda c: (c["val_macro_f1"], c["val_micro_p"]))
    else:
        conservative = max(candidates, key=lambda c: (c["val_micro_p"], c["val_macro_f1"]))

    return {
        "macro_f1_opt": best_macro,
        "micro_f1_opt": best_micro,
        "conservative_pr": conservative,
    }


def calibrate_shrunk_per_species_thresholds(
    Y_val: np.ndarray,
    P_val: np.ndarray,
    global_threshold: float,
    shrinkage_k: float = 15.0,
    grid: list[float] | None = None,
) -> np.ndarray:
    """Experimental: support-aware per-species thresholds shrunk toward global_threshold."""
    t_grid = grid or THRESHOLD_GRID
    n_classes = Y_val.shape[1]
    out = np.full(n_classes, global_threshold, dtype=np.float32)
    for j in range(n_classes):
        n_pos = int(Y_val[:, j].sum())
        if n_pos == 0:
            continue
        best_t = global_threshold
        best_f1 = -1.0
        for t in t_grid:
            f1 = float(f1_score(Y_val[:, j], (P_val[:, j] >= t).astype(np.int32), zero_division=0))
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(t)
        alpha = n_pos / (n_pos + shrinkage_k)
        out[j] = float(round(alpha * best_t + (1.0 - alpha) * global_threshold, 4))
    return out


def _build_experiment_configs() -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for c_val in [0.001, 0.01, 0.1, 1.0, 10.0]:
        for cw in ["balanced", None]:
            cw_lbl = "balanced" if cw == "balanced" else "none"
            configs.append({
                "config_id": f"logreg_c{c_val}_{cw_lbl}",
                "family": "logistic_regression",
                "params": {"C": c_val, "class_weight": cw_lbl, "max_iter": 1000, "solver": "lbfgs"},
                "builder": lambda c=c_val, w=cw: OneVsRestClassifier(
                    LogisticRegression(C=c, class_weight=w, max_iter=1000, solver="lbfgs", random_state=42),
                    n_jobs=4,
                ),
            })
    # Experiment B: Alternative classifiers
    for c_svm, cw in [(0.1, "balanced"), (0.1, None)]:
        cw_lbl = "balanced" if cw == "balanced" else "none"
        configs.append({
            "config_id": f"linsvm_c{c_svm}_{cw_lbl}",
            "family": "linear_svm_calibrated",
            "params": {"C": c_svm, "class_weight": cw_lbl, "dual": False, "cv": 3},
            "builder": lambda c=c_svm, w=cw: OneVsRestClassifier(
                CalibratedClassifierCV(
                    LinearSVC(C=c, dual=False, tol=1e-3, class_weight=w, max_iter=1000, random_state=42),
                    cv=3,
                    method="sigmoid",
                ),
                n_jobs=4,
            ),
        })
    configs.append({
        "config_id": "rf_d16_balanced",
        "family": "random_forest",
        "params": {"n_estimators": 150, "max_depth": 16, "class_weight": "balanced_subsample"},
        "builder": lambda: RandomForestClassifier(
            n_estimators=150, max_depth=16, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=42, n_jobs=4,
        ),
    })
    configs.append({
        "config_id": "rf_d24_none",
        "family": "random_forest",
        "params": {"n_estimators": 150, "max_depth": 24, "class_weight": "none"},
        "builder": lambda: RandomForestClassifier(
            n_estimators=150, max_depth=24, min_samples_leaf=2,
            class_weight=None, random_state=42, n_jobs=4,
        ),
    })
    return configs


def _predict_probs(family: str, clf: Any, X: np.ndarray) -> np.ndarray:
    if family == "random_forest":
        return _extract_rf_probs(clf, X)
    return np.asarray(clf.predict_proba(X), dtype=np.float32)


def _ap_summary(Y_true: np.ndarray, P_prob: np.ndarray) -> tuple[float, float]:
    per_ap = [
        float(average_precision_score(Y_true[:, j], P_prob[:, j])) if Y_true[:, j].sum() > 0 else 0.0
        for j in range(Y_true.shape[1])
    ]
    macro_ap = float(np.mean(per_ap)) if per_ap else 0.0
    micro_ap = float(average_precision_score(Y_true.ravel(), P_prob.ravel())) if Y_true.sum() > 0 else 0.0
    return round(macro_ap, 4), round(micro_ap, 4)


def _slim_metrics(Y_true: np.ndarray, P_prob: np.ndarray, threshold: float | np.ndarray) -> dict[str, float]:
    if isinstance(threshold, np.ndarray):
        Y_pred = (P_prob >= threshold[None, :]).astype(np.int32)
    else:
        Y_pred = (P_prob >= threshold).astype(np.int32)
    macro_ap, micro_ap = _ap_summary(Y_true, P_prob)
    return {
        "macro_precision": round(float(precision_score(Y_true, Y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(Y_true, Y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(Y_true, Y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(Y_true, Y_pred, average="weighted", zero_division=0)), 4),
        "micro_precision": round(float(precision_score(Y_true, Y_pred, average="micro", zero_division=0)), 4),
        "micro_recall": round(float(recall_score(Y_true, Y_pred, average="micro", zero_division=0)), 4),
        "micro_f1": round(float(f1_score(Y_true, Y_pred, average="micro", zero_division=0)), 4),
        "macro_ap": macro_ap,
        "micro_ap": micro_ap,
    }


def run_stage8b_experiments(root_dir: str | Path | None = None) -> dict[str, Any]:
    t_start = time.perf_counter()
    root = Path(root_dir) if root_dir else DEFAULT_ROOT
    exp_dir = root / "datasets" / "phase8" / "experiments" / "stage8b"
    exp_dir.mkdir(parents=True, exist_ok=True)

    leakage = json.loads((root / "datasets" / "phase8" / "reports" / "phase8_split_leakage_report.json").read_text(encoding="utf-8"))
    stage8a_report = json.loads((root / "datasets" / "phase8" / "reports" / "phase8_eval_report.json").read_text(encoding="utf-8"))
    species_lookup = _load_species_lookup(root)

    bn_map, bn_meta = _load_npz_embeddings(root / "datasets" / "phase8" / "embeddings" / "birdnet" / "soundscape_birdnet_v3.npz")
    pv_map, pv_meta = _load_npz_embeddings(root / "datasets" / "phase8" / "embeddings" / "perch" / "soundscape_perch_v2.npz")

    configs = _build_experiment_configs()
    config_manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "threshold_grid": THRESHOLD_GRID,
        "configs": [{"config_id": c["config_id"], "family": c["family"], "params": c["params"]} for c in configs],
        "embedding_sources": {"birdnet_v3": bn_meta, "perch_v2": pv_meta},
    }
    (exp_dir / "stage8b_experiment_config.json").write_text(json.dumps(config_manifest, indent=2), encoding="utf-8")

    val_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    per_species_rows: list[dict[str, Any]] = []
    winners: dict[str, dict[str, Any]] = {"birdnet_v3": {}, "perch_v2": {}}
    threshold_analysis: dict[str, dict[str, Any]] = {"birdnet_v3": {}, "perch_v2": {}}
    learning_curves: dict[str, list[dict[str, Any]]] = {}

    for model_key, emb_map in [("birdnet_v3", bn_map), ("perch_v2", pv_map)]:
        for regime in ["recording_heldout", "site_heldout"]:
            eligible = leakage[regime]["eligible_species"]
            split_dir = root / "datasets" / "phase8" / "splits" / regime
            tr = _load_split_xy(split_dir / "train.csv", emb_map, eligible)
            va = _load_split_xy(split_dir / "validation.csv", emb_map, eligible)
            te = _load_split_xy(split_dir / "test.csv", emb_map, eligible)

            best_entry: dict[str, Any] | None = None
            best_clf: Any = None
            best_P_tr: np.ndarray | None = None
            best_P_va: np.ndarray | None = None

            for cfg in configs:
                cid = cfg["config_id"]
                print(f"[Stage8B][{model_key}/{regime}] Fitting {cid}...", flush=True)
                t0 = time.perf_counter()
                clf = cfg["builder"]()
                clf.fit(tr["X"], tr["Y"])
                fit_s = round(time.perf_counter() - t0, 2)

                P_tr = _predict_probs(cfg["family"], clf, tr["X"])
                P_va = _predict_probs(cfg["family"], clf, va["X"])

                thresh_opts = select_validation_thresholds(va["Y"], P_va)
                t_opt = thresh_opts["macro_f1_opt"]["threshold"]
                tr_m = _slim_metrics(tr["Y"], P_tr, t_opt)
                va_m = _slim_metrics(va["Y"], P_va, t_opt)

                row = {
                    "model": model_key,
                    "regime": regime,
                    "config_id": cid,
                    "family": cfg["family"],
                    "C": cfg["params"].get("C", ""),
                    "class_weight": cfg["params"].get("class_weight", ""),
                    "fit_time_s": fit_s,
                    "val_thresh_macro_f1": t_opt,
                    "val_thresh_micro_f1": thresh_opts["micro_f1_opt"]["threshold"],
                    "val_thresh_conservative": thresh_opts["conservative_pr"]["threshold"],
                    "train_macro_f1": tr_m["macro_f1"],
                    "val_macro_f1": va_m["macro_f1"],
                    "macro_f1_gap": round(tr_m["macro_f1"] - va_m["macro_f1"], 4),
                    "train_micro_f1": tr_m["micro_f1"],
                    "val_micro_f1": va_m["micro_f1"],
                    "train_weighted_f1": tr_m["weighted_f1"],
                    "val_weighted_f1": va_m["weighted_f1"],
                    "train_macro_ap": tr_m["macro_ap"],
                    "val_macro_ap": va_m["macro_ap"],
                    "macro_ap_gap": round(tr_m["macro_ap"] - va_m["macro_ap"], 4),
                    "train_micro_ap": tr_m["micro_ap"],
                    "val_micro_ap": va_m["micro_ap"],
                }
                val_rows.append(row)

                if best_entry is None or (row["val_macro_f1"], row["val_macro_ap"]) > (best_entry["val_macro_f1"], best_entry["val_macro_ap"]):
                    best_entry = dict(row)
                    best_entry["thresh_opts"] = thresh_opts
                    best_clf = clf
                    best_P_tr = P_tr
                    best_P_va = P_va

            assert best_entry is not None and best_clf is not None and best_P_tr is not None and best_P_va is not None

            # Single-pass evaluation on untouched test split for the validation-selected winner
            P_te = _predict_probs(best_entry["family"], best_clf, te["X"])
            t_seg = best_entry["val_thresh_macro_f1"]
            te_seg_full = _compute_multilabel_metrics(
                te["Y"], P_te, t_seg, eligible, species_lookup, te["recording_filenames"]
            )

            # Threshold strategies on test (for reporting Experiment C)
            t_micro = best_entry["thresh_opts"]["micro_f1_opt"]["threshold"]
            t_cons = best_entry["thresh_opts"]["conservative_pr"]["threshold"]
            t_shrunk = calibrate_shrunk_per_species_thresholds(va["Y"], best_P_va, t_seg, shrinkage_k=15.0)
            threshold_analysis[model_key][regime] = {
                "macro_f1_opt": {"threshold": t_seg, **_slim_metrics(te["Y"], P_te, t_seg)},
                "micro_f1_opt": {"threshold": t_micro, **_slim_metrics(te["Y"], P_te, t_micro)},
                "conservative_pr": {"threshold": t_cons, **_slim_metrics(te["Y"], P_te, t_cons)},
                "experimental_shrunk_per_species": {
                    "shrinkage_k": 15.0,
                    "thresh_min": round(float(np.min(t_shrunk)), 3),
                    "thresh_median": round(float(np.median(t_shrunk)), 3),
                    "thresh_max": round(float(np.max(t_shrunk)), 3),
                    **_slim_metrics(te["Y"], P_te, t_shrunk),
                },
            }

            # Recording-level aggregation (threshold calibrated on validation recordings only)
            _, Y_tr_r, P_tr_r = _aggregate_recording_level(tr["recording_filenames"], tr["Y"], best_P_tr)
            _, Y_va_r, P_va_r = _aggregate_recording_level(va["recording_filenames"], va["Y"], best_P_va)
            te_recs, Y_te_r, P_te_r = _aggregate_recording_level(te["recording_filenames"], te["Y"], P_te)

            rec_thresh_opts = select_validation_thresholds(Y_va_r, P_va_r)
            t_rec = rec_thresh_opts["macro_f1_opt"]["threshold"]
            tr_rec_m = _slim_metrics(Y_tr_r, P_tr_r, t_rec)
            va_rec_m = _slim_metrics(Y_va_r, P_va_r, t_rec)
            te_rec_full = _compute_multilabel_metrics(Y_te_r, P_te_r, t_rec, eligible, species_lookup, None)

            s8a_seg = stage8a_report["evaluations"][model_key][regime]["segment_level_test"]
            s8a_rec = stage8a_report["evaluations"][model_key][regime]["recording_level_test"]

            test_rows.append({
                "model": model_key,
                "regime": regime,
                "level": "segment",
                "selected_config": best_entry["config_id"],
                "threshold": t_seg,
                "n_items": len(te["X"]),
                "macro_f1": te_seg_full["macro_f1"],
                "micro_f1": te_seg_full["micro_f1"],
                "weighted_f1": te_seg_full["weighted_f1"],
                "macro_ap": te_seg_full["macro_ap"],
                "micro_ap": te_seg_full["micro_ap"],
                "macro_precision": te_seg_full["macro_precision"],
                "macro_recall": te_seg_full["macro_recall"],
                "stage8a_macro_f1": s8a_seg["macro_f1"],
                "delta_macro_f1_vs_8a": round(te_seg_full["macro_f1"] - s8a_seg["macro_f1"], 4),
                "stage8a_macro_ap": s8a_seg["macro_ap"],
                "delta_macro_ap_vs_8a": round(te_seg_full["macro_ap"] - s8a_seg["macro_ap"], 4),
            })
            test_rows.append({
                "model": model_key,
                "regime": regime,
                "level": "recording",
                "selected_config": best_entry["config_id"],
                "threshold": t_rec,
                "n_items": len(te_recs),
                "macro_f1": te_rec_full["macro_f1"],
                "micro_f1": te_rec_full["micro_f1"],
                "weighted_f1": te_rec_full["weighted_f1"],
                "macro_ap": te_rec_full["macro_ap"],
                "micro_ap": te_rec_full["micro_ap"],
                "macro_precision": te_rec_full["macro_precision"],
                "macro_recall": te_rec_full["macro_recall"],
                "stage8a_macro_f1": s8a_rec["macro_f1"],
                "delta_macro_f1_vs_8a": round(te_rec_full["macro_f1"] - s8a_rec["macro_f1"], 4),
                "stage8a_macro_ap": s8a_rec["macro_ap"],
                "delta_macro_ap_vs_8a": round(te_rec_full["macro_ap"] - s8a_rec["macro_ap"], 4),
            })

            for sp_code, sp_m in te_seg_full["per_species"].items():
                s8a_sp = s8a_seg["per_species"].get(sp_code, {})
                per_species_rows.append({
                    "model": model_key,
                    "regime": regime,
                    "selected_config": best_entry["config_id"],
                    "ebird_code": sp_code,
                    "common_name": sp_m["common_name"],
                    "test_seg_support": sp_m["support"],
                    "test_rec_support": sp_m["recording_support"],
                    "precision": sp_m["precision"],
                    "recall": sp_m["recall"],
                    "f1": sp_m["f1"],
                    "average_precision": sp_m["average_precision"],
                    "stage8a_f1": s8a_sp.get("f1", 0.0),
                    "delta_f1_vs_8a": round(sp_m["f1"] - float(s8a_sp.get("f1", 0.0)), 4),
                })

            winners[model_key][regime] = {
                "selected_config": best_entry["config_id"],
                "family": best_entry["family"],
                "segment_level": {
                    "threshold": t_seg,
                    "train": {k: best_entry[f"train_{k}"] for k in ["macro_f1", "micro_f1", "weighted_f1", "macro_ap", "micro_ap"]},
                    "validation": {k: best_entry[f"val_{k}"] for k in ["macro_f1", "micro_f1", "weighted_f1", "macro_ap", "micro_ap"]},
                    "test": {k: te_seg_full[k] for k in ["macro_f1", "micro_f1", "weighted_f1", "macro_ap", "micro_ap", "macro_precision", "macro_recall"]},
                },
                "recording_level": {
                    "threshold": t_rec,
                    "train": tr_rec_m,
                    "validation": va_rec_m,
                    "test": {k: te_rec_full[k] for k in ["macro_f1", "micro_f1", "weighted_f1", "macro_ap", "micro_ap", "macro_precision", "macro_recall"]},
                },
                "stage8a_comparison": {
                    "seg_macro_f1_delta": round(te_seg_full["macro_f1"] - s8a_seg["macro_f1"], 4),
                    "seg_macro_ap_delta": round(te_seg_full["macro_ap"] - s8a_seg["macro_ap"], 4),
                    "rec_macro_f1_delta": round(te_rec_full["macro_f1"] - s8a_rec["macro_f1"], 4),
                    "rec_macro_ap_delta": round(te_rec_full["macro_ap"] - s8a_rec["macro_ap"], 4),
                },
            }

            # Learning curves for the winning recording_heldout configuration
            if regime == "recording_heldout":
                win_builder = next(c["builder"] for c in configs if c["config_id"] == best_entry["config_id"])
                win_fam = best_entry["family"]
                unique_tr_recs = sorted(set(tr["recording_filenames"]))
                rng = np.random.default_rng(42)
                perm_recs = list(rng.permutation(unique_tr_recs))
                lc_list = []
                for frac in [0.2, 0.4, 0.6, 0.8, 1.0]:
                    keep = set(perm_recs[: max(1, int(round(len(perm_recs) * frac)))])
                    idx = [i for i, r in enumerate(tr["recording_filenames"]) if r in keep]
                    lc_clf = win_builder()
                    lc_clf.fit(tr["X"][idx], tr["Y"][idx])
                    P_sub = _predict_probs(win_fam, lc_clf, tr["X"][idx])
                    P_va_lc = _predict_probs(win_fam, lc_clf, va["X"])
                    t_lc = select_validation_thresholds(va["Y"], P_va_lc)["macro_f1_opt"]["threshold"]
                    tr_m_lc = _slim_metrics(tr["Y"][idx], P_sub, t_lc)
                    va_m_lc = _slim_metrics(va["Y"], P_va_lc, t_lc)
                    lc_list.append({
                        "fraction": frac,
                        "n_train_recordings": len(keep),
                        "n_train_segments": len(idx),
                        "threshold": t_lc,
                        "train_macro_f1": tr_m_lc["macro_f1"],
                        "val_macro_f1": va_m_lc["macro_f1"],
                        "train_micro_f1": tr_m_lc["micro_f1"],
                        "val_micro_f1": va_m_lc["micro_f1"],
                        "val_macro_ap": va_m_lc["macro_ap"],
                    })
                learning_curves[model_key] = lc_list

    # Write CSV tables
    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _write_csv(exp_dir / "stage8b_validation_comparison.csv", val_rows)
    _write_csv(exp_dir / "stage8b_test_comparison.csv", test_rows)
    _write_csv(exp_dir / "stage8b_per_species_comparison.csv", per_species_rows)

    # Generate 4 required visualizations
    _plot_stage8b_charts(exp_dir, val_rows, winners, threshold_analysis, learning_curves, stage8a_report)

    elapsed_s = round(time.perf_counter() - t_start, 2)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed_s,
        "winners": winners,
        "threshold_analysis": threshold_analysis,
        "learning_curves": learning_curves,
    }
    (exp_dir / "stage8b_generalization_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_markdown_report(exp_dir / "stage8b_generalization_report.md", report, val_rows)
    return report


def _plot_stage8b_charts(
    exp_dir: Path,
    val_rows: list[dict[str, Any]],
    winners: dict[str, dict[str, Any]],
    threshold_analysis: dict[str, dict[str, Any]],
    learning_curves: dict[str, list[dict[str, Any]]],
    stage8a_report: dict[str, Any],
) -> None:
    # 1. Learning curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, mk, title in zip(axes, ["birdnet_v3", "perch_v2"], ["BirdNET 3.0", "Perch v2"]):
        lc = learning_curves[mk]
        xs = [r["n_train_segments"] for r in lc]
        ax.plot(xs, [r["train_macro_f1"] for r in lc], "o-", label="Train Macro F1", color="#2b6cb0")
        ax.plot(xs, [r["val_macro_f1"] for r in lc], "s-", label="Val Macro F1", color="#ed8936")
        ax.plot(xs, [r["val_macro_ap"] for r in lc], "^--", label="Val Macro AP", color="#38a169")
        ax.set_xlabel("Training Segments (5s)")
        ax.set_ylabel("Score")
        ax.set_title(f"{title} ({winners[mk]['recording_heldout']['selected_config']})")
        ax.set_ylim(0, 1.0)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    plt.suptitle("Stage 8B Learning Curves (Recording-Held-Out)")
    plt.tight_layout()
    plt.savefig(exp_dir / "stage8b_learning_curves.png", dpi=150)
    plt.close(fig)

    # 2. Regularization comparison (C sweep, balanced vs none, recording_heldout)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    cs = [0.001, 0.01, 0.1, 1.0, 10.0]
    for ax, mk, title in zip(axes, ["birdnet_v3", "perch_v2"], ["BirdNET 3.0", "Perch v2"]):
        for cw, color in [("balanced", "#2b6cb0"), ("none", "#ed8936")]:
            sub = [r for r in val_rows if r["model"] == mk and r["regime"] == "recording_heldout" and r["family"] == "logistic_regression" and r["class_weight"] == cw]
            sub_map = {float(r["C"]): r for r in sub}
            ax.plot(cs, [sub_map[c]["val_macro_f1"] for c in cs], "o-", color=color, label=f"Val Macro F1 ({cw})")
            ax.plot(cs, [sub_map[c]["train_macro_f1"] for c in cs], "o--", color=color, alpha=0.5, label=f"Train Macro F1 ({cw})")
        ax.set_xscale("log")
        ax.set_xlabel("Regularization C (log scale)")
        ax.set_ylabel("Macro F1")
        ax.set_title(f"{title}: C & Class Weight Sweep")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5)
    plt.suptitle("Stage 8B Experiment A: Logistic Regression Regularization")
    plt.tight_layout()
    plt.savefig(exp_dir / "stage8b_regularization_comparison.png", dpi=150)
    plt.close(fig)

    # 3. Recording-held-out vs Site-held-out (Stage 8A vs Stage 8B Test Macro F1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, level in zip(axes, ["segment", "recording"]):
        labels = ["BN Rec-HO", "PV Rec-HO", "BN Site-HO", "PV Site-HO"]
        pairs = [("birdnet_v3", "recording_heldout"), ("perch_v2", "recording_heldout"), ("birdnet_v3", "site_heldout"), ("perch_v2", "site_heldout")]
        s8a_vals = [stage8a_report["evaluations"][m][r][f"{level}_level_test"]["macro_f1"] for m, r in pairs]
        s8b_vals = [winners[m][r][f"{level}_level"]["test"]["macro_f1"] for m, r in pairs]
        x = np.arange(len(labels))
        ax.bar(x - 0.18, s8a_vals, 0.35, label="Stage 8A Baseline", color="#a0aec0")
        ax.bar(x + 0.18, s8b_vals, 0.35, label="Stage 8B Optimized", color="#3182ce")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 0.35)
        ax.set_ylabel("Test Macro F1")
        ax.set_title(f"{level.title()}-Level Test Macro F1")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    plt.suptitle("Stage 8A vs Stage 8B: Recording-Held-Out & Site-Held-Out")
    plt.tight_layout()
    plt.savefig(exp_dir / "stage8b_recording_vs_site_performance.png", dpi=150)
    plt.close(fig)

    # 4. Threshold strategy comparison (Test Macro F1 & Micro F1)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    strats = ["macro_f1_opt", "micro_f1_opt", "conservative_pr", "experimental_shrunk_per_species"]
    strat_lbls = ["Macro-F1 Opt", "Micro-F1 Opt", "Conservative PR", "Shrunk Per-Sp (Exp)"]
    for ax, mk, title in zip(axes, ["birdnet_v3", "perch_v2"], ["BirdNET 3.0", "Perch v2"]):
        ta = threshold_analysis[mk]["recording_heldout"]
        x = np.arange(len(strats))
        ax.bar(x - 0.18, [ta[s]["macro_f1"] for s in strats], 0.35, label="Test Macro F1", color="#2b6cb0")
        ax.bar(x + 0.18, [ta[s]["micro_f1"] for s in strats], 0.35, label="Test Micro F1", color="#ed8936")
        ax.set_xticks(x)
        ax.set_xticklabels(strat_lbls, fontsize=8)
        ax.set_ylim(0, 0.6)
        ax.set_title(f"{title} (Recording-Held-Out)")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    plt.suptitle("Stage 8B Experiment C: Validation-Calibrated Threshold Strategies")
    plt.tight_layout()
    plt.savefig(exp_dir / "stage8b_threshold_comparison.png", dpi=150)
    plt.close(fig)


def _write_markdown_report(path: Path, report: dict[str, Any], val_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Stage 8B: Classifier Optimization and Generalization Report",
        "",
        f"- Generated (UTC): `{report['generated_at_utc']}`",
        f"- Total elapsed time: `{report['elapsed_seconds']}s`",
        "",
        "## Selected Configurations & Held-Out Test vs Stage 8A",
        "",
        "| Model | Regime | Selected Config | Seg Thresh | Seg Macro F1 (Δ vs 8A) | Seg Micro F1 | Seg Macro AP (Δ vs 8A) | Rec Thresh | Rec Macro F1 (Δ vs 8A) | Rec Macro AP |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mk in ["birdnet_v3", "perch_v2"]:
        for reg in ["recording_heldout", "site_heldout"]:
            w = report["winners"][mk][reg]
            st = w["segment_level"]["test"]
            rt = w["recording_level"]["test"]
            d = w["stage8a_comparison"]
            lines.append(
                f"| `{mk}` | `{reg}` | `{w['selected_config']}` | {w['segment_level']['threshold']} | "
                f"{st['macro_f1']:.4f} ({d['seg_macro_f1_delta']:+.4f}) | {st['micro_f1']:.4f} | "
                f"{st['macro_ap']:.4f} ({d['seg_macro_ap_delta']:+.4f}) | {w['recording_level']['threshold']} | "
                f"{rt['macro_f1']:.4f} ({d['rec_macro_f1_delta']:+.4f}) | {rt['macro_ap']:.4f} |"
            )
    lines.extend(["", "## Train–Validation Generalization Gap (Selected Winners)", ""])
    for mk in ["birdnet_v3", "perch_v2"]:
        for reg in ["recording_heldout", "site_heldout"]:
            w = report["winners"][mk][reg]
            tr = w["segment_level"]["train"]
            va = w["segment_level"]["validation"]
            lines.append(
                f"- `{mk}` / `{reg}` (`{w['selected_config']}`): "
                f"Train Macro F1 `{tr['macro_f1']:.4f}` → Val `{va['macro_f1']:.4f}` (gap `{tr['macro_f1'] - va['macro_f1']:+.4f}`), "
                f"Train Macro AP `{tr['macro_ap']:.4f}` → Val `{va['macro_ap']:.4f}` (gap `{tr['macro_ap'] - va['macro_ap']:+.4f}`)."
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    out = run_stage8b_experiments()
    print("STAGE8B_DONE:", json.dumps({"elapsed_seconds": out["elapsed_seconds"], "winners": {m: {r: out["winners"][m][r]["selected_config"] for r in out["winners"][m]} for m in out["winners"]}}))
