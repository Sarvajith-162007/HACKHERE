"""Stage 8D Phase 3-4 (Validation Only): Evaluate D1/D2 augmentation & classifier configs.

Strictly keeps the held-out test set untouched until explicit approval.
"""

from __future__ import annotations

import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from src.training.phase8_multilabel_eval import (
    _aggregate_recording_level,
    _load_npz_embeddings,
    _load_split_xy,
)
from src.training.stage8b_classifier_opt import (
    _slim_metrics,
    calibrate_shrunk_per_species_thresholds,
    select_validation_thresholds,
)

DEFAULT_ROOT = Path(__file__).resolve().parents[2]
C_GRID = [0.01, 0.05, 0.1, 0.5, 1.0]


def _load_aug_xy(
    npz_path: Path,
    eligible_species: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(npz_path, allow_pickle=False)
    embs = data["embeddings"]
    valid = data["valid_mask"]
    codes_arr = data["ebird_codes"]
    sp_to_idx = {sp: i for i, sp in enumerate(eligible_species)}

    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    for idx in range(len(embs)):
        if not bool(valid[idx]):
            continue
        y = np.zeros(len(eligible_species), dtype=np.int32)
        for c in str(codes_arr[idx]).split("|"):
            c = c.strip()
            if c in sp_to_idx:
                y[sp_to_idx[c]] = 1
        x_list.append(embs[idx].astype(np.float32, copy=False))
        y_list.append(y)
    return np.vstack(x_list), np.vstack(y_list)


def run_stage8d_validation_experiments(root_dir: str | Path | None = None) -> dict[str, Any]:
    t_start = time.perf_counter()
    root = Path(root_dir) if root_dir else DEFAULT_ROOT
    exp_dir = root / "datasets" / "phase8" / "experiments" / "stage8d"
    rep_dir = exp_dir / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)

    leakage = json.loads(
        (root / "datasets" / "phase8" / "reports" / "phase8_split_leakage_report.json").read_text(encoding="utf-8")
    )
    eligible = leakage["site_heldout"]["eligible_species"]
    split_dir = root / "datasets" / "phase8" / "splits" / "site_heldout"

    # Load original D0 embeddings (train + validation ONLY; test is untouched)
    bn_map, _ = _load_npz_embeddings(
        root / "datasets" / "phase8" / "embeddings" / "birdnet" / "soundscape_birdnet_v3.npz"
    )
    pv_map, _ = _load_npz_embeddings(
        root / "datasets" / "phase8" / "embeddings" / "perch" / "soundscape_perch_v2.npz"
    )

    val_rows: list[dict[str, Any]] = []
    best_by_model: dict[str, dict[str, Any]] = {}
    d0_baseline_by_model: dict[str, dict[str, Any]] = {}

    for model_key, emb_key, emb_map in [
        ("birdnet_v3", "birdnet", bn_map),
        ("perch_v2", "perch", pv_map),
    ]:
        tr0 = _load_split_xy(split_dir / "train.csv", emb_map, eligible)
        va = _load_split_xy(split_dir / "validation.csv", emb_map, eligible)

        d1_npz = exp_dir / "embeddings" / emb_key / f"train_d1_{emb_key}.npz"
        d2_npz = exp_dir / "embeddings" / emb_key / f"train_d2_{emb_key}.npz"
        X_d1, Y_d1 = _load_aug_xy(d1_npz, eligible)
        X_d2, Y_d2 = _load_aug_xy(d2_npz, eligible)

        data_variants = {
            "D0": (tr0["X"], tr0["Y"]),
            "D0+D1": (np.vstack([tr0["X"], X_d1]), np.vstack([tr0["Y"], Y_d1])),
            "D0+D2": (np.vstack([tr0["X"], X_d2]), np.vstack([tr0["Y"], Y_d2])),
            "D0+D1+D2": (np.vstack([tr0["X"], X_d1, X_d2]), np.vstack([tr0["Y"], Y_d1, Y_d2])),
        }

        best_entry: dict[str, Any] | None = None
        for dv_name, (X_tr, Y_tr) in data_variants.items():
            for c_val in C_GRID:
                for cw in ("balanced", None):
                    cw_lbl = "balanced" if cw == "balanced" else "none"
                    print(f"[Stage8D-Val][{model_key}] {dv_name} C={c_val} cw={cw_lbl}...", flush=True)
                    t0 = time.perf_counter()
                    clf = OneVsRestClassifier(
                        LogisticRegression(
                            C=c_val,
                            class_weight=cw,
                            max_iter=1000,
                            solver="lbfgs",
                            random_state=42,
                        ),
                        n_jobs=4,
                    )
                    clf.fit(X_tr, Y_tr)
                    fit_s = round(time.perf_counter() - t0, 2)

                    P_tr = np.asarray(clf.predict_proba(X_tr), dtype=np.float32)
                    P_va = np.asarray(clf.predict_proba(va["X"]), dtype=np.float32)

                    thresh_opts = select_validation_thresholds(va["Y"], P_va)
                    t_seg = thresh_opts["macro_f1_opt"]["threshold"]
                    tr_m = _slim_metrics(Y_tr, P_tr, t_seg)
                    va_m = _slim_metrics(va["Y"], P_va, t_seg)

                    # Shrunk class-specific thresholds (validation only)
                    t_shrunk = calibrate_shrunk_per_species_thresholds(va["Y"], P_va, t_seg, shrinkage_k=15.0)
                    va_shrunk_m = _slim_metrics(va["Y"], P_va, t_shrunk)

                    # Recording-level validation
                    _, Y_va_r, P_va_r = _aggregate_recording_level(va["recording_filenames"], va["Y"], P_va)
                    rec_t = select_validation_thresholds(Y_va_r, P_va_r)["macro_f1_opt"]["threshold"]
                    va_rec_m = _slim_metrics(Y_va_r, P_va_r, rec_t)

                    row = {
                        "model": model_key,
                        "data_variant": dv_name,
                        "n_train_segments": int(len(X_tr)),
                        "C": c_val,
                        "class_weight": cw_lbl,
                        "fit_time_s": fit_s,
                        "val_seg_thresh": t_seg,
                        "train_seg_macro_f1": tr_m["macro_f1"],
                        "val_seg_macro_f1": va_m["macro_f1"],
                        "seg_macro_f1_gap": round(tr_m["macro_f1"] - va_m["macro_f1"], 4),
                        "val_seg_micro_f1": va_m["micro_f1"],
                        "val_seg_macro_ap": va_m["macro_ap"],
                        "val_seg_micro_ap": va_m["micro_ap"],
                        "val_seg_shrunk_macro_f1": va_shrunk_m["macro_f1"],
                        "val_rec_thresh": rec_t,
                        "val_rec_macro_f1": va_rec_m["macro_f1"],
                        "val_rec_micro_f1": va_rec_m["micro_f1"],
                        "val_rec_macro_ap": va_rec_m["macro_ap"],
                        "val_rec_micro_ap": va_rec_m["micro_ap"],
                    }
                    val_rows.append(row)

                    if dv_name == "D0" and (
                        (model_key == "perch_v2" and c_val == 0.1 and cw_lbl == "balanced")
                        or (model_key == "birdnet_v3" and c_val == 1.0 and cw_lbl == "balanced")
                    ):
                        d0_baseline_by_model[model_key] = row

                    if best_entry is None or (row["val_seg_macro_f1"], row["val_seg_macro_ap"]) > (
                        best_entry["val_seg_macro_f1"],
                        best_entry["val_seg_macro_ap"],
                    ):
                        best_entry = row

        assert best_entry is not None
        best_by_model[model_key] = best_entry

    csv_path = rep_dir / "stage8d_validation_comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(val_rows[0].keys()))
        w.writeheader()
        w.writerows(val_rows)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_set_touched": False,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "d0_stage8c_baselines_val": d0_baseline_by_model,
        "best_validation_candidates": best_by_model,
    }
    (rep_dir / "stage8d_validation_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_stage8d_validation_experiments(), indent=2))
