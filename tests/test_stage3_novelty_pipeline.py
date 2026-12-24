"""Offline unit tests for Stage 3 quality gates, novelty scoring, HDBSCAN, and ecology."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression

from src.evaluation.ecological_correlator import EcologicalCorrelator
from src.evaluation.novelty_clustering import run_hdbscan_clustering
from src.evaluation.novelty_scorer import ReferenceNoveltyModel
from src.evaluation.quality_gates import assess_audio_quality, assess_visual_quality


def test_visual_quality_gate_rejects_low_res_and_blank(tmp_path: Path) -> None:
    small_p = tmp_path / "small.png"
    Image.new("RGB", (64, 64), color=(120, 120, 120)).save(small_p)
    qa = assess_visual_quality(small_p, embedding=np.ones(384, dtype=np.float32), min_side_px=256)
    assert qa.passed is False
    assert qa.status == "poor_quality_or_noise"
    assert any("low_resolution" in r for r in qa.reasons)


def test_audio_quality_gate_rejects_short_silent(tmp_path: Path) -> None:
    wav_p = tmp_path / "silent.wav"
    with wave.open(str(wav_p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(16000, dtype="<i2").tobytes())
    qa = assess_audio_quality(wav_p, embedding=np.ones(1280, dtype=np.float32))
    assert qa.passed is False
    assert qa.status == "poor_quality_or_noise"


def test_novelty_scorer_distinguishes_four_states() -> None:
    rng = np.random.default_rng(123)
    c0 = np.eye(1, 32, 0, dtype=np.float32)[0]
    c1 = np.eye(1, 32, 1, dtype=np.float32)[0]

    tr_e = np.vstack([c0 + rng.normal(0, 0.25, (20, 32)), c1 + rng.normal(0, 0.25, (20, 32))]).astype(np.float32)
    tr_y = ["sp_a"] * 20 + ["sp_b"] * 20
    clf = LogisticRegression(C=5.0, max_iter=500).fit(tr_e, tr_y)

    va_e = np.vstack([c0 + rng.normal(0, 0.25, (10, 32)), c1 + rng.normal(0, 0.25, (10, 32))]).astype(np.float32)
    model = ReferenceNoveltyModel("visual_test").fit(tr_e, tr_y)
    model.calibrate_thresholds(va_e, clf, clf.classes_.tolist())

    # 4 probe cases: known, ambiguous/uncertain, unfamiliar orthogonal vector, poor quality
    ambig = (0.72 * c0 + 0.69 * c1).astype(np.float32)
    ambig /= np.linalg.norm(ambig)
    unfam = np.eye(1, 32, 15, dtype=np.float32)[0]
    probes = np.vstack([c0, ambig, unfam, c0]).astype(np.float32)
    qas = [
        {"passed": True, "status": "acceptable", "reasons": []},
        {"passed": True, "status": "acceptable", "reasons": []},
        {"passed": True, "status": "acceptable", "reasons": []},
        {"passed": False, "status": "poor_quality_or_noise", "reasons": ["low_resolution"]},
    ]
    res = model.triage(probes, clf, clf.classes_.tolist(), qas)
    assert res[0]["triage_state"] == "known"
    assert res[1]["triage_state"] == "uncertain_known"
    assert res[2]["triage_state"] == "potentially_unfamiliar_biological"
    assert res[3]["triage_state"] == "poor_quality_or_noise"


def test_hdbscan_clustering_independent_modalities() -> None:
    rng = np.random.default_rng(7)
    g1 = np.eye(1, 16, 0, dtype=np.float32)[0] + rng.normal(0, 0.01, (6, 16))
    g2 = np.eye(1, 16, 5, dtype=np.float32)[0] + rng.normal(0, 0.01, (6, 16))
    embs = np.vstack([g1, g2]).astype(np.float32)
    out = run_hdbscan_clustering(embs, [f"obs_{i}" for i in range(12)], modality="visual_test", min_cluster_size=3, min_samples=2)
    assert out["num_clusters"] == 2
    assert out["silhouette_score"] is not None and out["silhouette_score"] > 0.8


def test_ecological_correlator_handles_missing_metadata(tmp_path: Path) -> None:
    corr = EcologicalCorrelator(tmp_path)
    out = corr.correlate(species_id=None, latitude=None, longitude=None, observation_date=None)
    assert out["geo_linked"] is False
    assert out["raster_linked"] is False
    assert out["climate_linked"] is False
    assert out["inferred_ecological_context"] == {}
