"""Modality-specific quality assessment gates for Stage 3 novelty discovery.

Separates poor-quality, corrupt, blurry, silent, or short observations
BEFORE novelty scoring so low quality is never misclassified as an unfamiliar species.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.training.birdnet_baseline import _safe_read_audio


@dataclass
class QualityAssessment:
    """Structured quality-gate output for a single visual or audio observation."""

    modality: str
    passed: bool
    status: str  # "acceptable" | "poor_quality_or_noise"
    reasons: list[str]
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_image_blur_variance(gray_array: np.ndarray) -> float:
    """Compute discrete Laplacian variance as a fast, dependency-free blur proxy."""
    arr = gray_array.astype(np.float32)
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0
    lap = (
        arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    return float(np.var(lap))


def assess_visual_quality(
    image_path: Path,
    embedding: np.ndarray | None = None,
    min_side_px: int = 256,
    min_blur_variance: float = 15.0,
    min_embedding_norm: float = 0.5,
) -> QualityAssessment:
    """Assess image readability, resolution, blur, and embedding validity."""
    reasons: list[str] = []
    metrics: dict[str, Any] = {
        "readable": False,
        "width": None,
        "height": None,
        "min_side_px": None,
        "blur_variance": None,
        "embedding_norm": None,
    }

    try:
        with Image.open(image_path) as im:
            w, h = im.size
            min_side = min(w, h)
            gray = np.asarray(im.convert("L").resize((224, 224)), dtype=np.float32)
            blur_var = compute_image_blur_variance(gray)
            metrics.update(
                {
                    "readable": True,
                    "width": int(w),
                    "height": int(h),
                    "min_side_px": int(min_side),
                    "blur_variance": round(blur_var, 3),
                }
            )
            if min_side < min_side_px:
                reasons.append(f"low_resolution:min_side={min_side}<{min_side_px}")
            if blur_var < min_blur_variance:
                reasons.append(f"low_blur_variance:{blur_var:.2f}<{min_blur_variance}")
    except Exception as exc:
        reasons.append(f"unreadable_image:{type(exc).__name__}")

    if embedding is not None:
        if np.isnan(embedding).any() or np.isinf(embedding).any():
            reasons.append("invalid_embedding_nan_or_inf")
            metrics["embedding_norm"] = 0.0
        else:
            norm = float(np.linalg.norm(embedding))
            metrics["embedding_norm"] = round(norm, 4)
            if norm < min_embedding_norm:
                reasons.append(f"low_embedding_norm:{norm:.3f}<{min_embedding_norm}")

    passed = len(reasons) == 0
    return QualityAssessment(
        modality="visual",
        passed=passed,
        status="acceptable" if passed else "poor_quality_or_noise",
        reasons=reasons,
        metrics=metrics,
    )


def compute_audio_snr_proxy_db(samples: np.ndarray, sr: int, frame_ms: int = 50) -> float:
    """Estimate uncalibrated 90th-vs-10th-percentile frame RMS dynamic range (dB).

    Note: This is an uncalibrated dynamic-range proxy, NOT a calibrated
    signal-to-noise ratio (SNR) against an external noise floor.
    """
    frame_len = max(1, int(sr * frame_ms / 1000))
    n_frames = len(samples) // frame_len
    if n_frames < 2:
        return 0.0
    trimmed = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(np.square(trimmed), axis=1))
    p90 = float(np.percentile(frame_rms, 90))
    p10 = float(np.percentile(frame_rms, 10))
    if p90 <= 1e-9:
        return 0.0
    return float(20.0 * np.log10((p90 + 1e-7) / (p10 + 1e-7)))


def assess_audio_quality(
    audio_path: Path,
    embedding: np.ndarray | None = None,
    valid_encoded: bool = True,
    min_duration_s: float = 2.0,
    min_rms: float = 0.0005,
    max_clipping_ratio: float = 0.01,
    min_snr_db: float = 3.0,
    min_embedding_norm: float = 0.5,
) -> QualityAssessment:
    """Assess audio readability, duration, silence/RMS, clipping, SNR proxy, and embedding."""
    reasons: list[str] = []
    metrics: dict[str, Any] = {
        "readable": False,
        "sample_rate_hz": None,
        "duration_s": None,
        "rms": None,
        "clipping_ratio": None,
        "snr_proxy_db": None,
        "embedding_norm": None,
        "valid_encoded": bool(valid_encoded),
    }

    try:
        data, sr = _safe_read_audio(audio_path)
        dur = float(len(data) / sr) if sr > 0 else 0.0
        rms = float(np.sqrt(np.mean(np.square(data)))) if len(data) > 0 else 0.0
        clip_ratio = float(np.mean(np.abs(data) >= 0.999)) if len(data) > 0 else 0.0
        snr_db = compute_audio_snr_proxy_db(data, sr)
        metrics.update(
            {
                "readable": True,
                "sample_rate_hz": int(sr),
                "duration_s": round(dur, 3),
                "rms": round(rms, 6),
                "clipping_ratio": round(clip_ratio, 6),
                "frame_rms_dynamic_range_db": round(snr_db, 3),
                "snr_proxy_db": round(snr_db, 3),
                "snr_metric_note": "Uncalibrated 90th-vs-10th-percentile 50ms frame RMS dynamic range (not a calibrated SNR).",
            }
        )
        if dur < min_duration_s:
            reasons.append(f"short_duration:{dur:.2f}s<{min_duration_s}s")
        if rms < min_rms:
            reasons.append(f"near_silent:rms={rms:.6f}<{min_rms}")
        if clip_ratio >= max_clipping_ratio:
            reasons.append(f"high_clipping:{clip_ratio:.4f}>={max_clipping_ratio}")
        if snr_db < min_snr_db:
            reasons.append(f"low_snr_proxy:{snr_db:.2f}dB<{min_snr_db}dB")
    except Exception as exc:
        reasons.append(f"unreadable_audio:{type(exc).__name__}")

    if not valid_encoded:
        reasons.append("no_valid_encoded_segments")

    if embedding is not None:
        if np.isnan(embedding).any() or np.isinf(embedding).any():
            reasons.append("invalid_embedding_nan_or_inf")
            metrics["embedding_norm"] = 0.0
        else:
            norm = float(np.linalg.norm(embedding))
            metrics["embedding_norm"] = round(norm, 4)
            if norm < min_embedding_norm:
                reasons.append(f"low_embedding_norm:{norm:.3f}<{min_embedding_norm}")

    passed = len(reasons) == 0
    return QualityAssessment(
        modality="audio",
        passed=passed,
        status="acceptable" if passed else "poor_quality_or_noise",
        reasons=reasons,
        metrics=metrics,
    )
