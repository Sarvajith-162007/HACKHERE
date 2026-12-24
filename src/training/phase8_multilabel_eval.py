"""Stage 8A Phases F-I: Multilabel classification, independent evaluation, Stage 7 comparison, and visualizations."""

from __future__ import annotations

import csv
import json
import time
from collections import Counter, defaultdict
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
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    hamming_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

DEFAULT_ROOT = Path(__file__).resolve().parents[2]


def _load_species_lookup(root: Path) -> dict[str, dict[str, str]]:
    path = root / "datasets" / "audio" / "soundscape_data" / "species.csv"
    lookup: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            code = row["Species eBird Code"].strip()
            lookup[code] = {
                "scientific_name": row["Scientific Name"].strip(),
                "common_name": row["Common Name"].strip(),
            }
    return lookup


def _load_npz_embeddings(npz_path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    data = np.load(npz_path, allow_pickle=False)
    segment_ids = data["segment_ids"]
    embeddings = data["embeddings"]
    valid_mask = data["valid_mask"]
    emb_map: dict[str, np.ndarray] = {}
    invalid_count = 0
    for idx, seg_id in enumerate(segment_ids):
        if bool(valid_mask[idx]):
            emb_map[str(seg_id)] = embeddings[idx].astype(np.float32, copy=False)
        else:
            invalid_count += 1
    meta = {
        "npz_path": str(npz_path),
        "total_rows": int(len(segment_ids)),
        "valid_rows": len(emb_map),
        "invalid_rows": invalid_count,
        "embedding_dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
    }
    return emb_map, meta


def _load_split_xy(
    split_csv: Path,
    emb_map: dict[str, np.ndarray],
    eligible_species: list[str],
) -> dict[str, Any]:
    species_to_idx = {sp: i for i, sp in enumerate(eligible_species)}
    x_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    rec_ids: list[str] = []
    site_codes: list[str] = []
    seg_ids: list[str] = []
    missing_emb = 0

    with split_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            seg_id = row["segment_id"].strip()
            emb = emb_map.get(seg_id)
            if emb is None:
                missing_emb += 1
                continue
            y = np.zeros(len(eligible_species), dtype=np.int32)
            codes = [c.strip() for c in row["ebird_codes"].split("|") if c.strip()]
            for code in codes:
                if code in species_to_idx:
                    y[species_to_idx[code]] = 1
            x_rows.append(emb)
            y_rows.append(y)
            rec_ids.append(row["recording_filename"].strip())
            site_codes.append(row["site_code"].strip())
            seg_ids.append(seg_id)

    X = np.vstack(x_rows) if x_rows else np.zeros((0, 0), dtype=np.float32)
    Y = np.vstack(y_rows) if y_rows else np.zeros((0, len(eligible_species)), dtype=np.int32)
    return {
        "X": X,
        "Y": Y,
        "recording_filenames": rec_ids,
        "site_codes": site_codes,
        "segment_ids": seg_ids,
        "missing_embeddings": missing_emb,
    }


def _extract_rf_probs(clf: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
    raw = clf.predict_proba(X)
    n_samples = X.shape[0]
    n_classes = len(raw)
    probs = np.zeros((n_samples, n_classes), dtype=np.float32)
    for j, arr in enumerate(raw):
        if arr.shape[1] == 2:
            probs[:, j] = arr[:, 1]
        else:
            cls_val = int(clf.classes_[j][0])
            probs[:, j] = 1.0 if cls_val == 1 else 0.0
    return probs


def _build_classifiers() -> dict[str, Any]:
    # Embeddings are already L2-normalized unit vectors; avoiding StandardScaler
    # prevents ill-conditioned feature scaling and speeds up convergence.
    return {
        "logistic_regression": OneVsRestClassifier(
            LogisticRegression(
                C=1.0,
                max_iter=1000,
                class_weight="balanced",
                solver="lbfgs",
                random_state=42,
            ),
            n_jobs=4,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=24,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=4,
        ),
        "svm_calibrated": OneVsRestClassifier(
            CalibratedClassifierCV(
                LinearSVC(
                    C=0.5,
                    dual=False,
                    tol=1e-3,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
                cv=3,
                method="sigmoid",
            ),
            n_jobs=4,
        ),
    }


def _predict_probs(name: str, clf: Any, X: np.ndarray) -> np.ndarray:
    if name == "random_forest":
        return _extract_rf_probs(clf, X)
    return np.asarray(clf.predict_proba(X), dtype=np.float32)


def _calibrate_threshold(Y_val: np.ndarray, P_val: np.ndarray) -> tuple[float, float]:
    best_thresh = 0.5
    best_macro_f1 = -1.0
    for thresh in np.linspace(0.10, 0.85, 16):
        Y_hat = (P_val >= thresh).astype(np.int32)
        score = float(f1_score(Y_val, Y_hat, average="macro", zero_division=0))
        if score > best_macro_f1:
            best_macro_f1 = score
            best_thresh = float(round(float(thresh), 4))
    return best_thresh, best_macro_f1


def _aggregate_recording_level(
    rec_names: list[str],
    Y: np.ndarray,
    P: np.ndarray,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(rec_names):
        groups[rec].append(idx)
    ordered_recs = sorted(groups.keys())
    Y_rec = np.zeros((len(ordered_recs), Y.shape[1]), dtype=np.int32)
    P_rec = np.zeros((len(ordered_recs), P.shape[1]), dtype=np.float32)
    for r_idx, rec in enumerate(ordered_recs):
        idxs = groups[rec]
        Y_rec[r_idx] = Y[idxs].max(axis=0)
        P_rec[r_idx] = P[idxs].max(axis=0)
    return ordered_recs, Y_rec, P_rec


def _compute_multilabel_metrics(
    Y_true: np.ndarray,
    P_prob: np.ndarray,
    threshold: float,
    eligible_species: list[str],
    species_lookup: dict[str, dict[str, str]],
    rec_names: list[str] | None = None,
) -> dict[str, Any]:
    Y_pred = (P_prob >= threshold).astype(np.int32)
    macro_p = float(precision_score(Y_true, Y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(Y_true, Y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(Y_true, Y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(Y_true, Y_pred, average="weighted", zero_division=0))
    micro_p = float(precision_score(Y_true, Y_pred, average="micro", zero_division=0))
    micro_r = float(recall_score(Y_true, Y_pred, average="micro", zero_division=0))
    micro_f1 = float(f1_score(Y_true, Y_pred, average="micro", zero_division=0))
    h_loss = float(hamming_loss(Y_true, Y_pred))
    subset_acc = float(np.mean(np.all(Y_true == Y_pred, axis=1))) if len(Y_true) else 0.0

    per_class_ap: list[float] = []
    for j in range(Y_true.shape[1]):
        if Y_true[:, j].sum() > 0:
            per_class_ap.append(float(average_precision_score(Y_true[:, j], P_prob[:, j])))
        else:
            per_class_ap.append(0.0)
    macro_ap = float(np.mean(per_class_ap)) if per_class_ap else 0.0
    micro_ap = float(average_precision_score(Y_true.ravel(), P_prob.ravel())) if Y_true.sum() > 0 else 0.0

    # Top-1 / Top-3 any-hit accuracy on items that have at least 1 eligible species
    pos_mask = Y_true.sum(axis=1) > 0
    if np.any(pos_mask):
        P_pos = P_prob[pos_mask]
        Y_pos = Y_true[pos_mask]
        top1_idx = np.argmax(P_pos, axis=1)
        top1_hit = float(np.mean([Y_pos[i, top1_idx[i]] == 1 for i in range(len(P_pos))]))
        top3_idx = np.argsort(P_pos, axis=1)[:, -3:]
        top3_hit = float(np.mean([np.any(Y_pos[i, top3_idx[i]] == 1) for i in range(len(P_pos))]))
    else:
        top1_hit = 0.0
        top3_hit = 0.0

    per_p = precision_score(Y_true, Y_pred, average=None, zero_division=0)
    per_r = recall_score(Y_true, Y_pred, average=None, zero_division=0)
    per_f1 = f1_score(Y_true, Y_pred, average=None, zero_division=0)

    per_species: dict[str, dict[str, Any]] = {}
    for j, code in enumerate(eligible_species):
        rec_support = None
        if rec_names is not None:
            rec_support = len({rec_names[i] for i in range(len(rec_names)) if Y_true[i, j] == 1})
        info = species_lookup.get(code, {})
        per_species[code] = {
            "scientific_name": info.get("scientific_name", ""),
            "common_name": info.get("common_name", ""),
            "precision": round(float(per_p[j]), 4),
            "recall": round(float(per_r[j]), 4),
            "f1": round(float(per_f1[j]), 4),
            "average_precision": round(float(per_class_ap[j]), 4),
            "support": int(Y_true[:, j].sum()),
            "predicted_positives": int(Y_pred[:, j].sum()),
            "recording_support": rec_support if rec_support is not None else int(Y_true[:, j].sum()),
        }

    return {
        "n_items": int(len(Y_true)),
        "n_positive_items": int(np.sum(pos_mask)),
        "threshold": threshold,
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "micro_precision": round(micro_p, 4),
        "micro_recall": round(micro_r, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_ap": round(macro_ap, 4),
        "micro_ap": round(micro_ap, 4),
        "subset_accuracy": round(subset_acc, 4),
        "hamming_loss": round(h_loss, 4),
        "top1_any_hit_accuracy": round(top1_hit, 4),
        "top3_any_hit_accuracy": round(top3_hit, 4),
        "per_species": per_species,
    }


def _evaluate_model_regime(
    model_key: str,
    regime_name: str,
    emb_map: dict[str, np.ndarray],
    eligible_species: list[str],
    species_lookup: dict[str, dict[str, str]],
    root: Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    split_dir = root / "datasets" / "phase8" / "splits" / regime_name
    train_data = _load_split_xy(split_dir / "train.csv", emb_map, eligible_species)
    val_data = _load_split_xy(split_dir / "validation.csv", emb_map, eligible_species)
    test_data = _load_split_xy(split_dir / "test.csv", emb_map, eligible_species)

    classifiers = _build_classifiers()
    clf_validation_results: dict[str, dict[str, Any]] = {}
    trained_clfs: dict[str, Any] = {}
    val_probs_map: dict[str, np.ndarray] = {}

    for clf_name, clf in classifiers.items():
        print(f"[{model_key}/{regime_name}] Fitting {clf_name}...", flush=True)
        t0 = time.perf_counter()
        clf.fit(train_data["X"], train_data["Y"])
        fit_s = time.perf_counter() - t0
        P_val = _predict_probs(clf_name, clf, val_data["X"])
        best_t, val_macro_f1 = _calibrate_threshold(val_data["Y"], P_val)
        val_metrics = _compute_multilabel_metrics(
            val_data["Y"], P_val, best_t, eligible_species, species_lookup, val_data["recording_filenames"]
        )
        clf_validation_results[clf_name] = {
            "fit_time_s": round(fit_s, 2),
            "calibrated_threshold_segment": best_t,
            "val_macro_f1": round(val_macro_f1, 4),
            "val_micro_f1": val_metrics["micro_f1"],
            "val_macro_ap": val_metrics["macro_ap"],
        }
        trained_clfs[clf_name] = clf
        val_probs_map[clf_name] = P_val

    best_clf_name = max(
        clf_validation_results.keys(),
        key=lambda k: (clf_validation_results[k]["val_macro_f1"], clf_validation_results[k]["val_macro_ap"]),
    )
    best_clf = trained_clfs[best_clf_name]
    seg_thresh = clf_validation_results[best_clf_name]["calibrated_threshold_segment"]

    # Segment-level test evaluation (single pass on held-out test)
    P_test_seg = _predict_probs(best_clf_name, best_clf, test_data["X"])
    seg_test_metrics = _compute_multilabel_metrics(
        test_data["Y"], P_test_seg, seg_thresh, eligible_species, species_lookup, test_data["recording_filenames"]
    )

    # Recording-level threshold calibration on VALIDATION only, then evaluation on TEST
    _, Y_val_rec, P_val_rec = _aggregate_recording_level(
        val_data["recording_filenames"], val_data["Y"], val_probs_map[best_clf_name]
    )
    rec_thresh, val_rec_macro_f1 = _calibrate_threshold(Y_val_rec, P_val_rec)

    test_rec_names, Y_test_rec, P_test_rec = _aggregate_recording_level(
        test_data["recording_filenames"], test_data["Y"], P_test_seg
    )
    rec_test_metrics = _compute_multilabel_metrics(
        Y_test_rec, P_test_rec, rec_thresh, eligible_species, species_lookup, None
    )
    rec_test_metrics["val_recording_macro_f1"] = round(val_rec_macro_f1, 4)
    rec_test_metrics["n_independent_test_recordings"] = len(test_rec_names)

    result = {
        "model": model_key,
        "split_regime": regime_name,
        "eligible_species_count": len(eligible_species),
        "train_segments": int(len(train_data["X"])),
        "validation_segments": int(len(val_data["X"])),
        "test_segments": int(len(test_data["X"])),
        "train_recordings": len(set(train_data["recording_filenames"])),
        "validation_recordings": len(set(val_data["recording_filenames"])),
        "test_recordings": len(test_rec_names),
        "validation_classifier_comparison": clf_validation_results,
        "selected_classifier": best_clf_name,
        "segment_level_test": seg_test_metrics,
        "recording_level_test": rec_test_metrics,
    }
    pr_payload = {
        "Y_test_seg": test_data["Y"],
        "P_test_seg": P_test_seg,
        "Y_test_rec": Y_test_rec,
        "P_test_rec": P_test_rec,
    }
    return result, pr_payload


def _generate_visualizations(
    root: Path,
    report: dict[str, Any],
    pr_store: dict[tuple[str, str], dict[str, np.ndarray]],
) -> list[str]:
    out_dir = root / "datasets" / "phase8" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    # Load audit & species distribution
    audit_path = out_dir / "soundscape_dataset_audit.json"
    dist_csv = out_dir / "soundscape_species_distribution.csv"
    with audit_path.open("r", encoding="utf-8") as f:
        audit = json.load(f)
    with dist_csv.open("r", encoding="utf-8", newline="") as f:
        dist_rows = list(csv.DictReader(f))

    # 1. Species distribution chart (top 30 species by valid annotations)
    top30 = dist_rows[:30]
    fig, ax = plt.subplots(figsize=(12, 7))
    codes = [r["ebird_code"] for r in top30][::-1]
    counts = [int(r["annotation_count"]) for r in top30][::-1]
    recs = [int(r["recording_count"]) for r in top30][::-1]
    y_pos = np.arange(len(codes))
    ax.barh(y_pos, counts, color="#2b6cb0", label="Valid annotations")
    ax.barh(y_pos, recs, color="#ed8936", alpha=0.85, label="Unique recordings")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(codes, fontsize=8)
    ax.set_xlabel("Count")
    ax.set_title("Stage 8A Soundscape Top 30 Species: Valid Annotations vs Unique Recordings")
    ax.legend()
    plt.tight_layout()
    p1 = out_dir / "stage8_species_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    generated.append(p1.name)

    # 2. Class imbalance chart across all 116 species (log scale)
    all_counts = [max(int(r["annotation_count"]), 0) for r in dist_rows]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(range(1, len(all_counts) + 1), all_counts, marker="o", markersize=3, color="#2f855a")
    ax.set_yscale("log")
    ax.set_xlabel("Species Rank (1 to 116)")
    ax.set_ylabel("Valid Annotations (log scale)")
    ax.set_title("Stage 8A Soundscape Class Imbalance Across All 116 Species")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    p2 = out_dir / "stage8_class_imbalance.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    generated.append(p2.name)

    # 3. Recording duration distribution
    d_min, d_med, d_max = audit["duration_min_median_max_s"]
    d_mean = round((audit["total_duration_hours"] * 3600.0) / max(audit["total_files_on_disk"], 1), 2)
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = ["Min", "Mean", "Median", "Max"]
    vals = [d_min, d_mean, d_med, d_max]
    ax.bar(labels, vals, color=["#4a5568", "#3182ce", "#38a169", "#d69e2e"])
    ax.set_ylabel("Duration (seconds)")
    ax.set_title("Stage 8A Original FLAC Recording Duration Summary (n=1,115)")
    for i, v in enumerate(vals):
        ax.text(i, v + 4, f"{v:.1f}s", ha="center", fontsize=9)
    ax.set_ylim(0, max(vals) * 1.15)
    plt.tight_layout()
    p3 = out_dir / "stage8_recording_duration_distribution.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    generated.append(p3.name)

    # 4. Train/Validation/Test distribution (Recording-held-out vs Site-held-out)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, regime in zip(axes, ["recording_heldout", "site_heldout"]):
        r_info = report["evaluations"]["birdnet_v3"][regime]
        splits = ["Train", "Validation", "Test"]
        segs = [r_info["train_segments"], r_info["validation_segments"], r_info["test_segments"]]
        recs = [r_info["train_recordings"], r_info["validation_recordings"], r_info["test_recordings"]]
        x = np.arange(len(splits))
        ax.bar(x - 0.18, segs, width=0.35, label="5s Segments", color="#3182ce")
        ax2 = ax.twinx()
        ax2.bar(x + 0.18, recs, width=0.35, label="Recordings", color="#dd6b20")
        ax.set_xticks(x)
        ax.set_xticklabels(splits)
        ax.set_ylabel("5s Segments", color="#3182ce")
        ax2.set_ylabel("Recordings", color="#dd6b20")
        ax.set_title(f"{regime.replace('_', ' ').title()}")
    plt.suptitle("Stage 8A Leakage-Safe Split Distributions")
    plt.tight_layout()
    p4 = out_dir / "stage8_split_distribution.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    generated.append(p4.name)

    # 5. BirdNET vs Perch metric comparison (Recording-held-out & Site-held-out)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    metrics_keys = [("macro_f1", "Macro F1"), ("micro_f1", "Micro F1"), ("macro_ap", "Macro AP (mAP)")]
    for ax, level in zip(axes, ["segment_level_test", "recording_level_test"]):
        x = np.arange(len(metrics_keys))
        w = 0.2
        bn_rec = [report["evaluations"]["birdnet_v3"]["recording_heldout"][level][k] for k, _ in metrics_keys]
        pv_rec = [report["evaluations"]["perch_v2"]["recording_heldout"][level][k] for k, _ in metrics_keys]
        bn_site = [report["evaluations"]["birdnet_v3"]["site_heldout"][level][k] for k, _ in metrics_keys]
        pv_site = [report["evaluations"]["perch_v2"]["site_heldout"][level][k] for k, _ in metrics_keys]
        ax.bar(x - 1.5 * w, bn_rec, w, label="BirdNET (Rec-HO)", color="#2b6cb0")
        ax.bar(x - 0.5 * w, pv_rec, w, label="Perch v2 (Rec-HO)", color="#ed8936")
        ax.bar(x + 0.5 * w, bn_site, w, label="BirdNET (Site-HO)", color="#63b3ed")
        ax.bar(x + 1.5 * w, pv_site, w, label="Perch v2 (Site-HO)", color="#fbd38d")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in metrics_keys])
        ax.set_ylim(0, 1.0)
        ax.set_title(level.replace("_", " ").title())
        ax.legend(fontsize=7.5)
        ax.grid(axis="y", alpha=0.25)
    plt.suptitle("BirdNET 3.0 vs Perch v2 Multilabel Test Performance")
    plt.tight_layout()
    p5 = out_dir / "stage8_birdnet_vs_perch_metrics.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    generated.append(p5.name)

    # 6. Per-species F1 comparison (Recording-held-out, segment-level)
    bn_sp = report["evaluations"]["birdnet_v3"]["recording_heldout"]["segment_level_test"]["per_species"]
    pv_sp = report["evaluations"]["perch_v2"]["recording_heldout"]["segment_level_test"]["per_species"]
    sorted_sp = sorted(bn_sp.keys(), key=lambda c: bn_sp[c]["support"], reverse=True)[:25]
    fig, ax = plt.subplots(figsize=(12, 7.5))
    y = np.arange(len(sorted_sp))
    ax.barh(y - 0.18, [bn_sp[c]["f1"] for c in sorted_sp][::-1], height=0.35, label="BirdNET 3.0", color="#2b6cb0")
    ax.barh(y + 0.18, [pv_sp[c]["f1"] for c in sorted_sp][::-1], height=0.35, label="Perch v2", color="#ed8936")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{c} (n={bn_sp[c]['support']})" for c in sorted_sp][::-1], fontsize=8)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Segment-Level Test F1")
    ax.set_title("Per-Species Test F1 (Top 25 Eligible Species, Recording-Held-Out)")
    ax.legend()
    plt.tight_layout()
    p6 = out_dir / "stage8_per_species_f1_comparison.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    generated.append(p6.name)

    # 7. Precision-Recall curves (micro-averaged)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, regime in zip(axes, ["recording_heldout", "site_heldout"]):
        for model_key, color, lbl in [("birdnet_v3", "#2b6cb0", "BirdNET 3.0"), ("perch_v2", "#ed8936", "Perch v2")]:
            pl = pr_store[(model_key, regime)]
            prec, rec, _ = precision_recall_curve(pl["Y_test_seg"].ravel(), pl["P_test_seg"].ravel())
            ap = report["evaluations"][model_key][regime]["segment_level_test"]["micro_ap"]
            ax.plot(rec, prec, color=color, label=f"{lbl} (micro-AP={ap:.3f})")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"Micro-PR Curve: {regime.replace('_', ' ').title()}")
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    p7 = out_dir / "stage8_pr_curves.png"
    fig.savefig(p7, dpi=150)
    plt.close(fig)
    generated.append(p7.name)

    # 8. Multilabel per-species confusion summary (TP / FP / FN on recording-held-out test recordings)
    bn_rec_sp = report["evaluations"]["birdnet_v3"]["recording_heldout"]["recording_level_test"]["per_species"]
    top15 = sorted(bn_rec_sp.keys(), key=lambda c: bn_rec_sp[c]["support"], reverse=True)[:15]
    fig, ax = plt.subplots(figsize=(11, 6))
    y = np.arange(len(top15))
    tps = []
    fns = []
    fps = []
    for c in top15[::-1]:
        d = bn_rec_sp[c]
        tp = round(d["recall"] * d["support"])
        fn = max(d["support"] - tp, 0)
        fp = max(d["predicted_positives"] - tp, 0)
        tps.append(tp)
        fns.append(fn)
        fps.append(fp)
    ax.barh(y, tps, color="#38a169", label="True Positives (TP)")
    ax.barh(y, fns, left=tps, color="#e53e3e", label="False Negatives (FN)")
    ax.barh(y, fps, left=np.array(tps) + np.array(fns), color="#dd6b20", label="False Positives (FP)")
    ax.set_yticks(y)
    ax.set_yticklabels(top15[::-1], fontsize=9)
    ax.set_xlabel("Test Recordings Count")
    ax.set_title("BirdNET 3.0 Recording-Level Confusion Breakdown (Top 15 Species, Rec-Held-Out)")
    ax.legend()
    plt.tight_layout()
    p8 = out_dir / "stage8_top_species_confusion_summary.png"
    fig.savefig(p8, dpi=150)
    plt.close(fig)
    generated.append(p8.name)

    return generated


def run_stage8_evaluation(root_dir: str | Path | None = None) -> dict[str, Any]:
    root = Path(root_dir) if root_dir else DEFAULT_ROOT
    leakage_path = root / "datasets" / "phase8" / "reports" / "phase8_split_leakage_report.json"
    with leakage_path.open("r", encoding="utf-8") as f:
        leakage = json.load(f)

    species_lookup = _load_species_lookup(root)
    bn_map, bn_meta = _load_npz_embeddings(
        root / "datasets" / "phase8" / "embeddings" / "birdnet" / "soundscape_birdnet_v3.npz"
    )
    pv_map, pv_meta = _load_npz_embeddings(
        root / "datasets" / "phase8" / "embeddings" / "perch" / "soundscape_perch_v2.npz"
    )

    stage7_path = root / "datasets" / "reports" / "stage7_dual_audio_comparison.json"
    stage7_ref = {}
    if stage7_path.exists():
        with stage7_path.open("r", encoding="utf-8") as f:
            stage7_ref = json.load(f)

    evaluations: dict[str, dict[str, Any]] = {"birdnet_v3": {}, "perch_v2": {}}
    pr_store: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    for model_key, emb_map in [("birdnet_v3", bn_map), ("perch_v2", pv_map)]:
        for regime in ["recording_heldout", "site_heldout"]:
            eligible = leakage[regime]["eligible_species"]
            res, pr_pl = _evaluate_model_regime(
                model_key, regime, emb_map, eligible, species_lookup, root
            )
            evaluations[model_key][regime] = res
            pr_store[(model_key, regime)] = pr_pl

    stage7_comparison = {
        "note": (
            "Stage 7 (181 expanded field recordings, 8 single-label species across birds/amphibians/mammals) "
            "and Stage 8A (1,114 Western Ghats soundscape recordings / 16,581 5s multilabel segments, "
            "47 recording-held-out & 39 site-held-out bird species across 45 sites) are independent benchmarks "
            "and were NOT merged."
        ),
        "stage7_birdnet_v3_test": stage7_ref.get("models", {}).get("birdnet_v3", {}).get("test", {}),
        "stage7_perch_v2_test": stage7_ref.get("models", {}).get("perch_v2", {}).get("test", {}),
    }

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "embedding_provenance": {"birdnet_v3": bn_meta, "perch_v2": pv_meta},
        "excluded_rare_species": {
            "recording_heldout_count": leakage["recording_heldout"]["excluded_insufficient_species_count"],
            "recording_heldout_species": leakage["recording_heldout"]["excluded_insufficient_species"],
            "site_heldout_count": leakage["site_heldout"]["excluded_insufficient_species_count"],
            "site_heldout_species": leakage["site_heldout"]["excluded_insufficient_species"],
        },
        "evaluations": evaluations,
        "stage7_comparison": stage7_comparison,
    }

    out_dir = root / "datasets" / "phase8" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "phase8_eval_report.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    charts = _generate_visualizations(root, report, pr_store)
    report["visualizations"] = charts

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Write Markdown summary
    md_lines = [
        "# Stage 8A Western Ghats Soundscape Evaluation Report",
        "",
        f"- Generated (UTC): `{report['generated_at_utc']}`",
        f"- BirdNET 3.0 embeddings: `{bn_meta['valid_rows']}` valid / `{bn_meta['total_rows']}` total (`{bn_meta['embedding_dim']}` dims)",
        f"- Perch v2 embeddings: `{pv_meta['valid_rows']}` valid / `{pv_meta['total_rows']}` total (`{pv_meta['embedding_dim']}` dims)",
        "",
        "## Model & Regime Comparison (Held-Out Test)",
        "",
        "| Model | Split Regime | Eligible Species | Best Classifier | Seg Macro F1 | Seg Micro F1 | Seg mAP | Rec Macro F1 | Rec Micro F1 | Rec mAP |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mk in ["birdnet_v3", "perch_v2"]:
        for reg in ["recording_heldout", "site_heldout"]:
            ev = evaluations[mk][reg]
            st = ev["segment_level_test"]
            rt = ev["recording_level_test"]
            md_lines.append(
                f"| `{mk}` | `{reg}` | {ev['eligible_species_count']} | `{ev['selected_classifier']}` | "
                f"{st['macro_f1']:.4f} | {st['micro_f1']:.4f} | {st['macro_ap']:.4f} | "
                f"{rt['macro_f1']:.4f} | {rt['micro_f1']:.4f} | {rt['macro_ap']:.4f} |"
            )

    md_lines.extend([
        "",
        "## Excluded Insufficient-Sample Species",
        f"- Recording-held-out excluded: `{report['excluded_rare_species']['recording_heldout_count']}` species (retained in raw dataset for exploratory analysis, excluded from 3-way quantitative test).",
        f"- Site-held-out excluded: `{report['excluded_rare_species']['site_heldout_count']}` species.",
        "",
        "## Stage 7 Comparison Note",
        stage7_comparison["note"],
        "",
        "## Generated Visualizations",
        *[f"- `{c}`" for c in charts],
        "",
    ])
    md_path = out_dir / "phase8_eval_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return report


if __name__ == "__main__":
    summary = run_stage8_evaluation()
    print(json.dumps({
        "birdnet_rec_ho_seg_macro_f1": summary["evaluations"]["birdnet_v3"]["recording_heldout"]["segment_level_test"]["macro_f1"],
        "perch_rec_ho_seg_macro_f1": summary["evaluations"]["perch_v2"]["recording_heldout"]["segment_level_test"]["macro_f1"],
        "visualizations": summary["visualizations"],
    }, indent=2))
