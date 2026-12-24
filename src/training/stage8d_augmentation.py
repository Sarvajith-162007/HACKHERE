"""Stage 8D: Seeded training-only waveform augmentation and independent embedding extraction.

Applies biologically safe, pitch-preserving waveform transformations ONLY to
``datasets/phase8/splits/site_heldout/train.csv`` recordings, using unannotated
environmental background windows sampled exclusively from training recordings.
Validation and test data are never touched or augmented.
"""

from __future__ import annotations

import csv
import gc
import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal
from sklearn.preprocessing import normalize

from src.training.birdnet_baseline import pool_recording_embedding
from src.utils.path_manager import PathManager

DEFAULT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_RATE_HZ = 32000


def _biquad_shelf_sos(sr: int, freq_hz: float, gain_db: float, kind: str) -> np.ndarray:
    """Design a gentle first/second-order shelf filter in SOS form."""
    if abs(gain_db) < 0.05:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * freq_hz / float(sr)
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 / 2.0 * np.sqrt((A + 1.0 / A) * (1.0 / 0.7 - 1.0) + 2.0)
    sq_a = 2.0 * np.sqrt(A) * alpha
    if kind == "low":
        b0 = A * ((A + 1.0) - (A - 1.0) * cos_w0 + sq_a)
        b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cos_w0)
        b2 = A * ((A + 1.0) - (A - 1.0) * cos_w0 - sq_a)
        a0 = (A + 1.0) + (A - 1.0) * cos_w0 + sq_a
        a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cos_w0)
        a2 = (A + 1.0) + (A - 1.0) * cos_w0 - sq_a
    else:
        b0 = A * ((A + 1.0) + (A - 1.0) * cos_w0 + sq_a)
        b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w0)
        b2 = A * ((A + 1.0) + (A - 1.0) * cos_w0 - sq_a)
        a0 = (A + 1.0) - (A - 1.0) * cos_w0 + sq_a
        a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w0)
        a2 = (A + 1.0) - (A - 1.0) * cos_w0 - sq_a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _apply_d1(
    audio: np.ndarray,
    sr: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, float]]:
    """D1: ±6 dB gain, ±4 dB gentle shelf EQ, ±0.35 s pitch-preserving time shift."""
    out = audio.astype(np.float32, copy=True)
    # 1. Pitch-preserving mild time shift (±0.35 s)
    max_shift = min(int(0.35 * sr), max(1, len(out) // 10))
    shift = int(rng.integers(-max_shift, max_shift + 1))
    if shift != 0:
        out = np.roll(out, shift)

    # 2. Gentle 2-band shelf EQ (±4 dB)
    low_gain = float(rng.uniform(-4.0, 4.0))
    high_gain = float(rng.uniform(-4.0, 4.0))
    sos_low = _biquad_shelf_sos(sr, 400.0, low_gain, "low")
    sos_high = _biquad_shelf_sos(sr, 4000.0, high_gain, "high")
    out = signal.sosfilt(sos_low, out).astype(np.float32)
    out = signal.sosfilt(sos_high, out).astype(np.float32)

    # 3. Gain variation (±6 dB) with soft peak safety
    gain_db = float(rng.uniform(-6.0, 6.0))
    out = out * float(10.0 ** (gain_db / 20.0))
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 0.98:
        out = out * (0.98 / peak)

    return np.ascontiguousarray(out, dtype=np.float32), {
        "gain_db": round(gain_db, 3),
        "low_eq_db": round(low_gain, 3),
        "high_eq_db": round(high_gain, 3),
        "shift_samples": shift,
    }


def _apply_d2(
    audio: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    bg_pool: list[np.ndarray],
) -> tuple[np.ndarray, dict[str, float]]:
    """D2: D1 + training-only background noise mixing + mild time/freq masking."""
    out, info = _apply_d1(audio, sr, rng)

    # 1. Background noise mixing at controlled SNR (6 to 18 dB)
    snr_db = float(rng.uniform(6.0, 18.0))
    if bg_pool:
        bg = bg_pool[int(rng.integers(0, len(bg_pool)))]
        if len(bg) >= len(out):
            bg_seg = bg[: len(out)]
        else:
            bg_seg = np.resize(bg, len(out))
    else:
        bg_seg = rng.normal(0.0, 1.0, size=len(out)).astype(np.float32)

    sig_rms = float(np.sqrt(np.mean(np.square(out)))) + 1e-8
    bg_rms = float(np.sqrt(np.mean(np.square(bg_seg)))) + 1e-8
    target_bg_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    out = out + bg_seg * (target_bg_rms / bg_rms)

    # 2. Mild time masking (attenuate 0.15-0.35 s by -20 dB, avoiding hard-zero clicks)
    mask_len = int(float(rng.uniform(0.15, 0.35)) * sr)
    if len(out) > mask_len + 10:
        m0 = int(rng.integers(0, len(out) - mask_len))
        out[m0 : m0 + mask_len] *= 0.10

    # 3. Mild narrowband frequency masking (notch filter 800-8500 Hz, Q=8.0)
    f_notch = float(rng.uniform(800.0, min(8500.0, 0.45 * sr)))
    b_n, a_n = signal.iirnotch(f_notch, Q=8.0, fs=sr)
    out = signal.lfilter(b_n, a_n, out).astype(np.float32)

    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 0.98:
        out = out * (0.98 / peak)

    info["snr_db"] = round(snr_db, 3)
    info["notch_hz"] = round(f_notch, 1)
    return np.ascontiguousarray(out, dtype=np.float32), info


def collect_training_background_pool(
    root: Path,
    train_csv: Path,
    max_samples: int = 240,
    seed: int = 800,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Sample 5.0 s unannotated windows strictly from site_heldout training recordings."""
    ss_dir = root / "datasets" / "audio" / "soundscape_data"
    ann_csv = ss_dir / "annotation.csv"

    with train_csv.open("r", encoding="utf-8", newline="") as f:
        train_rows = list(csv.DictReader(f))
    train_recs = sorted({r["recording_filename"] for r in train_rows})
    train_sites = sorted({r["site_code"] for r in train_rows})

    annotated_windows: dict[str, set[int]] = defaultdict(set)
    with ann_csv.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            fn = r["Filename"].strip()
            st = float(r["Start Time (s)"])
            en = float(r["End Time (s)"])
            if en > st >= 0:
                for w in range(int(st // 5.0), int(max(st, en - 1e-6) // 5.0) + 1):
                    annotated_windows[fn].add(w)

    rng = np.random.default_rng(seed)
    shuffled_recs = list(train_recs)
    rng.shuffle(shuffled_recs)

    pool: list[np.ndarray] = []
    source_recs: set[str] = set()
    for fn in shuffled_recs:
        if len(pool) >= max_samples:
            break
        fpath = ss_dir / fn
        if not fpath.exists():
            continue
        with sf.SoundFile(str(fpath)) as fh:
            sr = int(fh.samplerate)
            n_wins = int(fh.frames // (5 * sr))
            unann = [w for w in range(n_wins) if w not in annotated_windows[fn]]
            if not unann:
                continue
            w_pick = int(unann[int(rng.integers(0, len(unann)))])
            fh.seek(w_pick * 5 * sr)
            arr = fh.read(5 * sr, dtype="float32", always_2d=False)
            if arr.ndim > 1:
                arr = np.mean(arr, axis=1)
            rms = float(np.sqrt(np.mean(np.square(arr)))) if len(arr) else 0.0
            if rms > 1e-4 and float(np.mean(np.abs(arr) >= 0.999)) < 0.01:
                pool.append(np.ascontiguousarray(arr, dtype=np.float32))
                source_recs.add(fn)

    meta = {
        "pool_size": len(pool),
        "unique_source_train_recordings": len(source_recs),
        "allowed_train_sites": len(train_sites),
        "strictly_training_only": True,
    }
    return pool, meta


def _read_train_batch(ss_dir: Path, rows: list[dict[str, str]]) -> list[tuple[np.ndarray, int]]:
    by_file: dict[str, list[tuple[int, dict[str, str]]]] = defaultdict(list)
    for idx, r in enumerate(rows):
        by_file[r["recording_filename"]].append((idx, r))
    out: list[tuple[np.ndarray, int] | None] = [None] * len(rows)
    for fn, items in by_file.items():
        with sf.SoundFile(str(ss_dir / fn)) as fh:
            sr = int(fh.samplerate)
            for idx, r in items:
                st = int(round(float(r["start_time_s"]) * sr))
                nf = int(round(float(r["duration_s"]) * sr))
                fh.seek(st)
                arr = fh.read(nf, dtype="float32", always_2d=False)
                if arr.ndim > 1:
                    arr = np.mean(arr, axis=1)
                out[idx] = (np.ascontiguousarray(arr, dtype=np.float32), sr)
    return [x for x in out if x is not None]


def extract_augmented_embeddings(
    aug_mode: str,
    model_key: str,
    seed: int,
    root_dir: str | Path | None = None,
    chunk_size: int = 1000,
    batch_size: int = 32,
    device: str = "CPU",
    bg_pool: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Generate D1 or D2 augmented embeddings for site_heldout/train.csv only."""
    import birdnet

    if aug_mode not in ("d1", "d2"):
        raise ValueError(f"Unsupported aug_mode: {aug_mode}")
    if model_key not in ("birdnet", "perch"):
        raise ValueError(f"Unsupported model_key: {model_key}")

    pm = PathManager.from_root(root_dir)
    root = pm.root
    ss_dir = pm.datasets_dir / "audio" / "soundscape_data"
    train_csv = pm.datasets_dir / "phase8" / "splits" / "site_heldout" / "train.csv"
    with train_csv.open("r", encoding="utf-8", newline="") as f:
        train_rows = list(csv.DictReader(f))

    if aug_mode == "d2" and bg_pool is None:
        bg_pool, _ = collect_training_background_pool(root, train_csv)

    if model_key == "birdnet":
        model = birdnet.load("acoustic", "3.0", "pt", precision="fp32")
        dim = 1280
        out_dir = pm.datasets_dir / "phase8" / "experiments" / "stage8d" / "embeddings" / "birdnet"
    else:
        model = birdnet.load_perch_v2(device="CPU")
        dim = 1536
        out_dir = pm.datasets_dir / "phase8" / "experiments" / "stage8d" / "embeddings" / "perch"

    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / f"train_{aug_mode}_{model_key}.npz"

    n_total = len(train_rows)
    all_embs = np.zeros((n_total, dim), dtype=np.float32)
    valid_mask = np.zeros((n_total,), dtype=bool)
    rng = np.random.default_rng(seed)

    rms_ratios: list[float] = []
    clip_count = 0
    nonfinite_count = 0

    t0 = time.perf_counter()
    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        batch_rows = train_rows[start:end]
        raw_arrays = _read_train_batch(ss_dir, batch_rows)
        aug_arrays: list[tuple[np.ndarray, int]] = []
        for arr, sr in raw_arrays:
            orig_rms = float(np.sqrt(np.mean(np.square(arr)))) + 1e-8
            if aug_mode == "d1":
                aug_arr, _ = _apply_d1(arr, sr, rng)
            else:
                aug_arr, _ = _apply_d2(arr, sr, rng, bg_pool or [])
            aug_rms = float(np.sqrt(np.mean(np.square(aug_arr)))) + 1e-8
            rms_ratios.append(aug_rms / orig_rms)
            if float(np.mean(np.abs(aug_arr) >= 0.999)) > 0.01:
                clip_count += 1
            if not np.all(np.isfinite(aug_arr)):
                nonfinite_count += 1
            aug_arrays.append((aug_arr, sr))

        enc = model.encode_arrays(
            aug_arrays,
            device=device,
            batch_size=batch_size,
            n_producers=1,
            n_workers=1,
        )
        for j in range(len(batch_rows)):
            seg_emb = np.asarray(enc.embeddings[j], dtype=np.float32)
            seg_mask = np.asarray(enc.embeddings_masked[j], dtype=bool)
            if not np.all(seg_mask):
                pooled = pool_recording_embedding(seg_emb, seg_mask)
                if np.all(np.isfinite(pooled)):
                    all_embs[start + j] = pooled
                    valid_mask[start + j] = True
        del raw_arrays, aug_arrays, enc
        gc.collect()

    elapsed_s = round(time.perf_counter() - t0, 2)
    all_embs = normalize(all_embs, norm="l2", axis=1).astype(np.float32)

    np.savez_compressed(
        out_npz,
        embeddings=all_embs,
        valid_mask=valid_mask,
        segment_ids=np.array([r["segment_id"] for r in train_rows]),
        recording_filenames=np.array([r["recording_filename"] for r in train_rows]),
        site_codes=np.array([r["site_code"] for r in train_rows]),
        ebird_codes=np.array([r["ebird_codes"] for r in train_rows]),
    )

    norms = np.linalg.norm(all_embs[valid_mask], axis=1)
    qc = {
        "aug_mode": aug_mode,
        "model_key": model_key,
        "seed": seed,
        "device": device,
        "embedding_dim": dim,
        "total_segments": n_total,
        "valid_encoded_segments": int(np.sum(valid_mask)),
        "all_finite_embeddings": bool(np.all(np.isfinite(all_embs))),
        "norm_min": round(float(np.min(norms)), 5) if len(norms) else 0.0,
        "norm_max": round(float(np.max(norms)), 5) if len(norms) else 0.0,
        "waveform_clip_segments": clip_count,
        "waveform_nonfinite_segments": nonfinite_count,
        "waveform_rms_ratio_p10_p50_p90": [
            round(float(np.percentile(rms_ratios, 10)), 3),
            round(float(np.percentile(rms_ratios, 50)), 3),
            round(float(np.percentile(rms_ratios, 90)), 3),
        ],
        "elapsed_seconds": elapsed_s,
        "output_npz": pm.relative_posix(out_npz),
    }
    (out_dir / f"train_{aug_mode}_{model_key}_qc.json").write_text(json.dumps(qc, indent=2), encoding="utf-8")
    return qc
