"""Offline unit tests for DINOv2 baseline classifier selection and metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.evaluation.classification_metrics import compute_classification_metrics
from src.evaluation.evaluation_report import save_evaluation_report
from src.training.dinov2_baseline import train_and_evaluate_classifier


def test_train_and_evaluate_classifier_selects_on_val_and_evaluates_test() -> None:
    rng = np.random.default_rng(42)
    # 3 separable species in 384-dim space
    centers = np.eye(3, 384, dtype=np.float32)

    def make_split(n_per_class: int) -> tuple[np.ndarray, np.ndarray]:
        embs = []
        labels = []
        for idx, name in enumerate(("sp_a", "sp_b", "sp_c")):
            pts = centers[idx] + rng.normal(0, 0.05, size=(n_per_class, 384)).astype(np.float32)
            pts /= np.linalg.norm(pts, axis=1, keepdims=True)
            embs.append(pts)
            labels.extend([name] * n_per_class)
        return np.vstack(embs), np.array(labels)

    tr_e, tr_y = make_split(20)
    va_e, va_y = make_split(5)
    te_e, te_y = make_split(5)

    res = train_and_evaluate_classifier(tr_e, tr_y, va_e, va_y, te_e, te_y, random_seed=42)
    assert res["validation_metrics"]["accuracy"] == 1.0
    assert res["test_metrics"]["accuracy"] == 1.0
    assert res["test_metrics"]["top3_accuracy"] == 1.0
    assert len(res["validation_search"]) == 10


def test_save_evaluation_report_writes_json_and_md(tmp_path: Path) -> None:
    metrics = compute_classification_metrics([0, 1, 0, 1], [0, 1, 0, 0], class_names=["a", "b"])
    report = {"test_metrics": metrics}
    jp = tmp_path / "eval.json"
    mp = tmp_path / "eval.md"
    save_evaluation_report(report, jp, mp, title="Test Eval")
    assert jp.exists()
    assert mp.exists()
    assert "Test Eval" in mp.read_text(encoding="utf-8")
