"""Tests for Stage 8D waveform augmentation and QC checks."""

from __future__ import annotations

import numpy as np

from src.training.stage8d_augmentation import _apply_d1, _apply_d2


def test_stage8d_d1_and_d2_preserve_shape_and_plausibility() -> None:
    sr = 32000
    t = np.linspace(0, 5.0, 5 * sr, endpoint=False, dtype=np.float32)
    sig = 0.25 * np.sin(2 * np.pi * 2400.0 * t).astype(np.float32)
    bg = [0.02 * np.random.default_rng(1).normal(size=5 * sr).astype(np.float32)]

    rng1 = np.random.default_rng(801)
    d1, info1 = _apply_d1(sig, sr, rng1)
    assert d1.shape == sig.shape
    assert d1.dtype == np.float32
    assert np.all(np.isfinite(d1))
    assert np.max(np.abs(d1)) <= 0.985
    assert -6.0 <= info1["gain_db"] <= 6.0

    rng2 = np.random.default_rng(802)
    d2, info2 = _apply_d2(sig, sr, rng2, bg)
    assert d2.shape == sig.shape
    assert d2.dtype == np.float32
    assert np.all(np.isfinite(d2))
    assert np.max(np.abs(d2)) <= 0.985
    assert 6.0 <= info2["snr_db"] <= 18.0
