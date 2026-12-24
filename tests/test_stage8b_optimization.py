"""Tests for Stage 8B classifier optimization and generalization experiments."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.training.stage8b_classifier_opt import (
    THRESHOLD_GRID,
    _build_experiment_configs,
    calibrate_shrunk_per_species_thresholds,
    select_validation_thresholds,
)

ROOT = Path(__file__).resolve().parents[1]


def test_stage8b_experiment_configs_include_logreg_svm_rf() -> None:
    cfgs = _build_experiment_configs()
    families = {c["family"] for c in cfgs}
    assert {"logistic_regression", "linear_svm_calibrated", "random_forest"} <= families
    # 5 C values * 2 class_weight + 2 linear_svm + 2 random_forest = 14
    assert len(cfgs) == 14


def test_stage8b_validation_threshold_strategies() -> None:
    Y_val = np.array(
        [
            [1, 0],
            [1, 0],
            [0, 1],
            [0, 0],
            [0, 0],
        ],
        dtype=np.int32,
    )
    P_val = np.array(
        [
            [0.85, 0.10],
            [0.62, 0.25],
            [0.20, 0.72],
            [0.45, 0.45],
            [0.10, 0.15],
        ],
        dtype=np.float32,
    )
    res = select_validation_thresholds(Y_val, P_val, grid=THRESHOLD_GRID)
    assert set(res.keys()) == {"macro_f1_opt", "micro_f1_opt", "conservative_pr"}
    assert res["macro_f1_opt"]["val_macro_f1"] == 1.0
    assert res["conservative_pr"]["val_micro_p"] >= 0.50


def test_stage8b_shrunk_per_species_thresholds() -> None:
    Y_val = np.array([[1, 0], [0, 0], [0, 0], [0, 1]], dtype=np.int32)
    P_val = np.array([[0.8, 0.1], [0.2, 0.1], [0.1, 0.2], [0.1, 0.9]], dtype=np.float32)
    global_t = 0.60
    shrunk = calibrate_shrunk_per_species_thresholds(Y_val, P_val, global_t, shrinkage_k=15.0)
    assert shrunk.shape == (2,)
    # With only 1 positive per class and k=15, alpha=1/16, so shrunk stays close to global_t
    assert np.all(np.abs(shrunk - global_t) <= 0.10)


def test_stage8b_outputs_and_preservation_if_present() -> None:
    exp_dir = ROOT / "datasets" / "phase8" / "experiments" / "stage8b"
    rep_json = exp_dir / "stage8b_generalization_report.json"
    if not rep_json.exists():
        pytest.skip("Stage 8B report not yet generated")
    rep = json.loads(rep_json.read_text(encoding="utf-8"))
    for mk in ("birdnet_v3", "perch_v2"):
        for reg in ("recording_heldout", "site_heldout"):
            assert reg in rep["winners"][mk]
    for fn in (
        "stage8b_experiment_config.json",
        "stage8b_validation_comparison.csv",
        "stage8b_test_comparison.csv",
        "stage8b_per_species_comparison.csv",
        "stage8b_generalization_report.md",
        "stage8b_learning_curves.png",
        "stage8b_regularization_comparison.png",
        "stage8b_recording_vs_site_performance.png",
        "stage8b_threshold_comparison.png",
    ):
        assert (exp_dir / fn).exists(), f"Missing Stage 8B deliverable: {fn}"
