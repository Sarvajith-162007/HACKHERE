"""Offline unit tests for BirdNET 3.0 baseline helpers and quality checks."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from src.training.birdnet_baseline import (
    check_audio_quality,
    pool_recording_embedding,
    train_and_evaluate_audio_classifier,
)


def _write_test_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_check_audio_quality_flags_short_and_silent(tmp_path: Path) -> None:
    sr = 16000
    short_wav = tmp_path / "short_silent.wav"
    _write_test_wav(short_wav, np.zeros(sr, dtype=np.float32), sr=sr)  # 1.0s silent
    q1 = check_audio_quality(short_wav)
    assert q1["readable"] is True
    assert "short_lt_2s" in q1["flags"]
    assert "near_silent" in q1["flags"]

    good_wav = tmp_path / "good.wav"
    t = np.linspace(0, 3.0, 3 * sr, endpoint=False, dtype=np.float32)
    _write_test_wav(good_wav, 0.25 * np.sin(2 * np.pi * 440 * t), sr=sr)
    q2 = check_audio_quality(good_wav)
    assert q2["readable"] is True
    assert q2["flags"] == []


def test_pool_recording_embedding_ignores_masked_segments() -> None:
    segs = np.array([[1.0, 0.0, 0.0], [999.0, 999.0, 999.0]], dtype=np.float32)
    mask = np.array([False, True])
    pooled = pool_recording_embedding(segs, mask)
    assert np.allclose(pooled, np.array([1.0, 0.0, 0.0], dtype=np.float32))


def test_train_and_evaluate_audio_classifier_filters_low_sample_species() -> None:
    rng = np.random.default_rng(7)
    c0 = np.eye(1, 1280, 0, dtype=np.float32)[0]
    c1 = np.eye(1, 1280, 1, dtype=np.float32)[0]
    c2 = np.eye(1, 1280, 2, dtype=np.float32)[0]

    tr_e = np.vstack([c0 + rng.normal(0, 0.02, (8, 1280)), c1 + rng.normal(0, 0.02, (8, 1280)), c2[None, :]])
    tr_y = np.array(["sp_a"] * 8 + ["sp_b"] * 8 + ["sp_low"])
    va_e = np.vstack([c0 + rng.normal(0, 0.02, (2, 1280)), c1 + rng.normal(0, 0.02, (2, 1280))])
    va_y = np.array(["sp_a"] * 2 + ["sp_b"] * 2)
    te_e = np.vstack([c0 + rng.normal(0, 0.02, (2, 1280)), c1 + rng.normal(0, 0.02, (2, 1280))])
    te_y = np.array(["sp_a"] * 2 + ["sp_b"] * 2)

    res = train_and_evaluate_audio_classifier(tr_e, tr_y, va_e, va_y, te_e, te_y)
    assert res["evaluated_species"] == ["sp_a", "sp_b"]
    assert res["excluded_low_sample_species"] == ["sp_low"]
    assert res["test_metrics"]["accuracy"] == 1.0
