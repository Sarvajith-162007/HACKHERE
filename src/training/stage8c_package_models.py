"""Stage 8C: Package the two validation-selected site-held-out classifiers for deployment.

Reconstructs ONLY the two selected configurations on the Stage 8A site-held-out
training split using cached embeddings, and serializes them to ``models/audio/stage8/``
without storing any training data or embeddings inside the joblib artifacts.
"""

from __future__ import annotations

import importlib.metadata as importlib_meta
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from src.training.phase8_multilabel_eval import (
    _load_npz_embeddings,
    _load_species_lookup,
    _load_split_xy,
)

DEFAULT_ROOT = Path(__file__).resolve().parents[2]


def _pkg_versions() -> dict[str, str]:
    pkgs = [
        "fastapi",
        "uvicorn",
        "python-multipart",
        "joblib",
        "scikit-learn",
        "numpy",
        "soundfile",
        "birdnet",
        "torch",
        "tensorflow",
    ]
    out: dict[str, str] = {}
    for p in pkgs:
        try:
            out[p] = importlib_meta.version(p)
        except importlib_meta.PackageNotFoundError:
            out[p] = "not-installed"
    return out


def package_stage8_models(root_dir: str | Path | None = None) -> dict[str, Any]:
    root = Path(root_dir) if root_dir else DEFAULT_ROOT
    out_dir = root / "models" / "audio" / "stage8"
    out_dir.mkdir(parents=True, exist_ok=True)

    leakage = json.loads(
        (root / "datasets" / "phase8" / "reports" / "phase8_split_leakage_report.json").read_text(encoding="utf-8")
    )
    eligible_species: list[str] = leakage["site_heldout"]["eligible_species"]
    species_lookup = _load_species_lookup(root)
    train_csv = root / "datasets" / "phase8" / "splits" / "site_heldout" / "train.csv"

    # Primary: Perch v2 (C=0.1, balanced)
    pv_map, pv_meta = _load_npz_embeddings(
        root / "datasets" / "phase8" / "embeddings" / "perch" / "soundscape_perch_v2.npz"
    )
    pv_tr = _load_split_xy(train_csv, pv_map, eligible_species)
    pv_clf = OneVsRestClassifier(
        LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, solver="lbfgs", random_state=42),
        n_jobs=4,
    )
    pv_clf.fit(pv_tr["X"], pv_tr["Y"])
    pv_path = out_dir / "perch_v2_classifier.joblib"
    joblib.dump(pv_clf, pv_path, compress=3)

    # Secondary: BirdNET 3.0 (C=1.0, balanced)
    bn_map, bn_meta = _load_npz_embeddings(
        root / "datasets" / "phase8" / "embeddings" / "birdnet" / "soundscape_birdnet_v3.npz"
    )
    bn_tr = _load_split_xy(train_csv, bn_map, eligible_species)
    bn_clf = OneVsRestClassifier(
        LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, solver="lbfgs", random_state=42),
        n_jobs=4,
    )
    bn_clf.fit(bn_tr["X"], bn_tr["Y"])
    bn_path = out_dir / "birdnet_v3_classifier.joblib"
    joblib.dump(bn_clf, bn_path, compress=3)

    species_details = [
        {
            "index": idx,
            "ebird_code": code,
            "scientific_name": species_lookup.get(code, {}).get("scientific_name", ""),
            "common_name": species_lookup.get(code, {}).get("common_name", ""),
        }
        for idx, code in enumerate(eligible_species)
    ]

    metadata: dict[str, Any] = {
        "artifact_version": "stage8c-v1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_rationale": (
            "Validation-selected site-held-out configurations from Stage 8B, prioritized for unseen-site generalization."
        ),
        "dataset_reference": {
            "name": "Western Ghats Annotated Soundscape Dataset (Project Dhvani / BirdCLEF 2024 subset)",
            "region": "Kodaikanal & Valparai, Tamil Nadu, India (Lat ~10.3, Lon ~77.2)",
            "split_regime": "site_heldout",
            "train_split_path": "datasets/phase8/splits/site_heldout/train.csv",
            "train_sites": 31,
            "train_recordings": len(set(pv_tr["recording_filenames"])),
            "train_segments": int(len(pv_tr["X"])),
        },
        "class_labels": eligible_species,
        "num_classes": len(eligible_species),
        "species_details": species_details,
        "preprocessing": {
            "channels": "mono (downmixed by mean if >1 channel)",
            "window_size_s": 5.0,
            "min_trailing_window_s": 2.0,
            "expected_sample_rate_hz": 32000,
            "bandpass_fmin_hz": 0,
            "bandpass_fmax_hz": 15000,
            "embedding_normalization": "L2-normalized",
        },
        "models": {
            "perch_v2": {
                "role": "primary",
                "artifact_file": "perch_v2_classifier.joblib",
                "artifact_size_bytes": pv_path.stat().st_size,
                "backbone_name": "Perch v2",
                "backbone_version": "Perch v2 (pb, TF SavedModel)",
                "embedding_dim": pv_meta["embedding_dim"],
                "expected_sample_rate_hz": 32000,
                "expected_window_length_s": 5.0,
                "classifier_config": {
                    "architecture": "OneVsRestClassifier(LogisticRegression)",
                    "C": 0.1,
                    "class_weight": "balanced",
                    "solver": "lbfgs",
                    "max_iter": 1000,
                    "random_state": 42,
                },
                "thresholds": {"segment": 0.50, "recording": 0.70},
                "recording_aggregation": "max_pool_across_valid_segments",
            },
            "birdnet_v3": {
                "role": "secondary",
                "artifact_file": "birdnet_v3_classifier.joblib",
                "artifact_size_bytes": bn_path.stat().st_size,
                "backbone_name": "BirdNET 3.0",
                "backbone_version": "BirdNET v3.0 (pt, fp32)",
                "embedding_dim": bn_meta["embedding_dim"],
                "expected_sample_rate_hz": 32000,
                "expected_window_length_s": 5.0,
                "internal_backbone_window_s": 3.0,
                "classifier_config": {
                    "architecture": "OneVsRestClassifier(LogisticRegression)",
                    "C": 1.0,
                    "class_weight": "balanced",
                    "solver": "lbfgs",
                    "max_iter": 1000,
                    "random_state": 42,
                },
                "thresholds": {"segment": 0.30, "recording": 0.70},
                "recording_aggregation": "max_pool_across_valid_segments",
            },
        },
        "package_versions": _pkg_versions(),
    }

    meta_path = out_dir / "model_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {
        "perch_v2_classifier": str(pv_path),
        "perch_v2_size_bytes": pv_path.stat().st_size,
        "birdnet_v3_classifier": str(bn_path),
        "birdnet_v3_size_bytes": bn_path.stat().st_size,
        "metadata_path": str(meta_path),
    }


if __name__ == "__main__":
    print(json.dumps(package_stage8_models(), indent=2))
