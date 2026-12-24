"""Phases D & E: Batched BirdNET 3.0 (1280-dim) & Perch v2 (1536-dim) extraction
for the 16,581 Western Ghats soundscape segments.

Extracts each unique segment once into:
- ``datasets/phase8/embeddings/birdnet/soundscape_birdnet_v3.npz``
- ``datasets/phase8/embeddings/perch/soundscape_perch_v2.npz``

Never concatenates BirdNET and Perch embeddings.
"""

from __future__ import annotations

import csv
import gc
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from sklearn.preprocessing import normalize

from src.training.birdnet_baseline import pool_recording_embedding
from src.utils.path_manager import PathManager


def _load_segments(seg_csv: Path) -> list[dict[str, str]]:
    with seg_csv.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _read_segment_arrays(
    ss_dir: Path,
    seg_batch: list[dict[str, str]],
) -> list[tuple[np.ndarray, int]]:
    """Group reads by recording_filename to minimize file opens."""
    by_file: dict[str, list[tuple[int, dict[str, str]]]] = defaultdict(list)
    for idx, row in enumerate(seg_batch):
        by_file[row["recording_filename"]].append((idx, row))

    out: list[tuple[np.ndarray, int] | None] = [None] * len(seg_batch)
    for fn, items in by_file.items():
        fpath = ss_dir / fn
        with sf.SoundFile(str(fpath)) as fh:
            sr = int(fh.samplerate)
            for idx, row in items:
                st_frame = int(round(float(row["start_time_s"]) * sr))
                n_frames = int(round(float(row["duration_s"]) * sr))
                fh.seek(st_frame)
                arr = fh.read(n_frames, dtype="float32", always_2d=False)
                if arr.ndim > 1:
                    arr = np.mean(arr, axis=1)
                out[idx] = (np.ascontiguousarray(arr, dtype=np.float32), sr)
    return [x for x in out if x is not None]


def extract_soundscape_embeddings(
    model_key: str,
    root_dir: str | Path | None = None,
    chunk_size: int = 1000,
    batch_size: int = 32,
    device: str = "CPU",
) -> dict[str, Any]:
    """Extract BirdNET 3.0 or Perch v2 embeddings for all soundscape segments."""
    import birdnet

    pm = PathManager.from_root(root_dir)
    ss_dir = pm.datasets_dir / "audio" / "soundscape_data"
    segments = _load_segments(pm.datasets_dir / "phase8" / "segments" / "soundscape_segments.csv")

    if model_key == "birdnet":
        model = birdnet.load("acoustic", "3.0", "pt", precision="fp32")
        out_dir = pm.datasets_dir / "phase8" / "embeddings" / "birdnet"
        out_npz = out_dir / "soundscape_birdnet_v3.npz"
        expected_dim = 1280
        model_version = "BirdNET v3.0 (pt, fp32)"
    elif model_key == "perch":
        model = birdnet.load_perch_v2(device="CPU")
        out_dir = pm.datasets_dir / "phase8" / "embeddings" / "perch"
        out_npz = out_dir / "soundscape_perch_v2.npz"
        expected_dim = 1536
        model_version = "Perch v2 (pb, TF SavedModel)"
    else:
        raise ValueError(f"Unsupported model_key: {model_key}")

    out_dir.mkdir(parents=True, exist_ok=True)
    n_total = len(segments)
    all_embs = np.zeros((n_total, expected_dim), dtype=np.float32)
    valid_mask = np.zeros((n_total,), dtype=bool)

    t0 = time.perf_counter()
    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        batch_rows = segments[start:end]
        arrays = _read_segment_arrays(ss_dir, batch_rows)
        enc_res = model.encode_arrays(
            arrays,
            device=device,
            batch_size=batch_size,
            n_producers=1,
            n_workers=1,
        )
        for j in range(len(batch_rows)):
            seg_emb = np.asarray(enc_res.embeddings[j], dtype=np.float32)
            seg_mask = np.asarray(enc_res.embeddings_masked[j], dtype=bool)
            if not np.all(seg_mask):
                all_embs[start + j] = pool_recording_embedding(seg_emb, seg_mask)
                valid_mask[start + j] = True
        del arrays, enc_res
        gc.collect()

    elapsed_s = round(time.perf_counter() - t0, 2)
    all_embs = normalize(all_embs, norm="l2", axis=1).astype(np.float32)

    np.savez_compressed(
        out_npz,
        embeddings=all_embs,
        valid_mask=valid_mask,
        segment_ids=np.array([r["segment_id"] for r in segments]),
        recording_filenames=np.array([r["recording_filename"] for r in segments]),
        site_codes=np.array([r["site_code"] for r in segments]),
        start_times_s=np.array([float(r["start_time_s"]) for r in segments], dtype=np.float32),
        end_times_s=np.array([float(r["end_time_s"]) for r in segments], dtype=np.float32),
        ebird_codes=np.array([r["ebird_codes"] for r in segments]),
    )

    meta = {
        "model_key": model_key,
        "model_version": model_version,
        "device": device,
        "embedding_dim": expected_dim,
        "total_segments": n_total,
        "valid_encoded_segments": int(np.sum(valid_mask)),
        "elapsed_seconds": elapsed_s,
        "output_npz": pm.relative_posix(out_npz),
    }
    (out_dir / f"{model_key}_extraction_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
