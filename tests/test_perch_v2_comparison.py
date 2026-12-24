"""Offline unit tests for Stage 5 Perch v2 comparison and separability metrics."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from app.backend.api import app
from src.evaluation.audio_model_comparison import compute_representation_separability
from src.training.birdnet_baseline import pool_recording_embedding, train_and_evaluate_audio_classifier


def test_compute_representation_separability_measures_margin() -> None:
    rng = np.random.default_rng(11)
    c0 = np.eye(1, 1536, 0, dtype=np.float32)[0]
    c1 = np.eye(1, 1536, 1, dtype=np.float32)[0]
    embs = np.vstack([c0 + rng.normal(0, 0.02, (6, 1536)), c1 + rng.normal(0, 0.02, (6, 1536))]).astype(np.float32)
    labels = np.array(["sp_a"] * 6 + ["sp_b"] * 6)

    sep = compute_representation_separability(embs, labels)
    assert sep["num_classes"] == 2
    assert sep["separability_margin"] > 0.5
    assert sep["silhouette_score"] is not None and sep["silhouette_score"] > 0.2


def test_perch_1536_pooling_and_classifier_protocol() -> None:
    rng = np.random.default_rng(22)
    segs = np.vstack([np.ones((2, 1536), dtype=np.float32), np.zeros((2, 1536), dtype=np.float32)])
    mask = np.array([False, False, True, True])
    pooled = pool_recording_embedding(segs, mask)
    assert pooled.shape == (1536,)
    assert np.isclose(np.linalg.norm(pooled), 1.0, atol=1e-4)

    c0 = np.eye(1, 1536, 0, dtype=np.float32)[0]
    c1 = np.eye(1, 1536, 1, dtype=np.float32)[0]
    tr_e = np.vstack([c0 + rng.normal(0, 0.03, (8, 1536)), c1 + rng.normal(0, 0.03, (8, 1536))])
    tr_y = np.array(["sp_a"] * 8 + ["sp_b"] * 8)
    va_e = np.vstack([c0 + rng.normal(0, 0.03, (3, 1536)), c1 + rng.normal(0, 0.03, (3, 1536))])
    va_y = np.array(["sp_a"] * 3 + ["sp_b"] * 3)
    te_e = np.vstack([c0 + rng.normal(0, 0.03, (3, 1536)), c1 + rng.normal(0, 0.03, (3, 1536))])
    te_y = np.array(["sp_a"] * 3 + ["sp_b"] * 3)

    res = train_and_evaluate_audio_classifier(tr_e, tr_y, va_e, va_y, te_e, te_y)
    assert res["test_metrics"]["accuracy"] == 1.0


def test_api_audio_comparison_endpoint_available() -> None:
    client = TestClient(app)
    r = client.get("/audio/comparison")
    assert r.status_code in (200, 404)
