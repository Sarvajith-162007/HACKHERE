"""Stage 8C: Reusable inference module for Western Ghats soundscape audio classification.

Reuses the exact Stage 8A 5.0 s windowing, L2-normalized embedding extraction,
and max-pooled recording aggregation without mixing BirdNET and Perch spaces.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.preprocessing import normalize

from src.training.birdnet_baseline import _safe_read_audio, pool_recording_embedding
from src.utils.path_manager import PathManager

DEFAULT_ROOT = Path(__file__).resolve().parents[2]
WINDOW_SIZE_S = 5.0
MIN_WINDOW_S = 2.0
SUPPORTED_MODELS = ("perch_v2", "birdnet_v3")
SUPPORTED_GRANULARITIES = ("segment", "recording")

SCIENTIFIC_DISCLAIMER = (
    "Model-generated bioacoustic predictions are probabilistic screening evidence only; "
    "they do not confirm species presence or represent a new species discovery and require "
    "expert ecological verification."
)

_CACHE_LOCK = threading.Lock()
_CLASSIFIER_CACHE: dict[str, dict[str, Any]] = {}
_BACKBONE_CACHE: dict[str, Any] = {}


def _ensure_cache_env(root: Path) -> None:
    """Keep BirdNET/TF caches off constrained system drives if not already set."""
    default_appdata = root.parent / ".birdnet_appdata"
    default_tmp = root.parent / ".tmp"
    if "APPDATA" not in os.environ and default_appdata.exists():
        os.environ["APPDATA"] = str(default_appdata)
    if "KERAS_HOME" not in os.environ and default_tmp.exists():
        os.environ["KERAS_HOME"] = str(default_tmp / ".keras")


def load_audio_models(
    root_dir: str | Path | None = None,
    load_backbones: bool = False,
) -> dict[str, Any]:
    """Load serialized Stage 8C classifiers and metadata (cached singleton)."""
    root = Path(root_dir) if root_dir else PathManager.from_root().root
    cache_key = str(root.resolve())
    with _CACHE_LOCK:
        if cache_key not in _CLASSIFIER_CACHE:
            model_dir = root / "models" / "audio" / "stage8"
            meta_path = model_dir / "model_metadata.json"
            if not meta_path.exists():
                raise FileNotFoundError(f"Stage 8C metadata not found: {meta_path}")
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            perch_clf = joblib.load(model_dir / metadata["models"]["perch_v2"]["artifact_file"])
            birdnet_clf = joblib.load(model_dir / metadata["models"]["birdnet_v3"]["artifact_file"])
            _CLASSIFIER_CACHE[cache_key] = {
                "metadata": metadata,
                "perch_v2": perch_clf,
                "birdnet_v3": birdnet_clf,
            }
        bundle = dict(_CLASSIFIER_CACHE[cache_key])

    if load_backbones:
        bundle["backbones"] = {
            "perch_v2": _get_backbone("perch_v2", root),
            "birdnet_v3": _get_backbone("birdnet_v3", root),
        }
    return bundle


def _get_backbone(model_key: str, root: Path) -> Any:
    if model_key not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model '{model_key}'. Choose from {SUPPORTED_MODELS}.")
    with _CACHE_LOCK:
        if model_key not in _BACKBONE_CACHE:
            _ensure_cache_env(root)
            import birdnet

            if model_key == "perch_v2":
                _BACKBONE_CACHE[model_key] = birdnet.load_perch_v2(device="CPU")
            else:
                _BACKBONE_CACHE[model_key] = birdnet.load("acoustic", "3.0", "pt", precision="fp32")
        return _BACKBONE_CACHE[model_key]


def _slice_5s_windows(audio: np.ndarray, sr: int) -> list[dict[str, Any]]:
    """Slice mono float32 audio into 5.0 s windows matching Stage 8A segmentation."""
    total_dur = len(audio) / float(sr) if sr > 0 else 0.0
    if total_dur < MIN_WINDOW_S:
        raise ValueError(
            f"Audio duration ({total_dur:.2f}s) is shorter than minimum {MIN_WINDOW_S:.1f}s window."
        )
    windows: list[dict[str, Any]] = []
    win_samples = int(round(WINDOW_SIZE_S * sr))
    min_samples = int(round(MIN_WINDOW_S * sr))
    idx = 0
    for start_sample in range(0, len(audio), win_samples):
        chunk = audio[start_sample : start_sample + win_samples]
        if len(chunk) < min_samples:
            continue
        t0 = round(start_sample / float(sr), 3)
        t1 = round((start_sample + len(chunk)) / float(sr), 3)
        windows.append({
            "segment_index": idx,
            "start_time_s": t0,
            "end_time_s": t1,
            "duration_s": round(t1 - t0, 3),
            "array": np.ascontiguousarray(chunk, dtype=np.float32),
        })
        idx += 1
    if not windows:
        raise ValueError("No valid >= 2.0 s audio windows could be extracted.")
    return windows


def _encode_windows(model_key: str, windows: list[dict[str, Any]], sr: int, root: Path) -> np.ndarray:
    backbone = _get_backbone(model_key, root)
    arrays = [(w["array"], sr) for w in windows]
    device = "CPU"
    if model_key == "birdnet_v3":
        try:
            import torch

            if torch.cuda.is_available():
                device = "GPU"
        except Exception:
            device = "CPU"

    enc = backbone.encode_arrays(
        arrays,
        device=device,
        batch_size=min(16, max(1, len(arrays))),
        n_producers=1,
        n_workers=1,
    )
    dim = 1536 if model_key == "perch_v2" else 1280
    embs = np.zeros((len(windows), dim), dtype=np.float32)
    for j in range(len(windows)):
        seg_emb = np.asarray(enc.embeddings[j], dtype=np.float32)
        seg_mask = np.asarray(enc.embeddings_masked[j], dtype=bool)
        if np.all(seg_mask):
            raise ValueError(f"Backbone '{model_key}' failed to encode window {j} (all embeddings masked).")
        embs[j] = pool_recording_embedding(seg_emb, seg_mask)
    return normalize(embs, norm="l2", axis=1).astype(np.float32)


def _format_species_preds(
    probs: np.ndarray,
    threshold: float,
    species_details: list[dict[str, Any]],
    top_k: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    above: list[dict[str, Any]] = []
    all_items: list[dict[str, Any]] = []
    for idx, meta in enumerate(species_details):
        p = round(float(probs[idx]), 4)
        item = {
            "ebird_code": meta["ebird_code"],
            "common_name": meta["common_name"],
            "scientific_name": meta["scientific_name"],
            "probability": p,
        }
        all_items.append(item)
        if p >= threshold:
            above.append(item)
    above.sort(key=lambda x: x["probability"], reverse=True)
    all_items.sort(key=lambda x: x["probability"], reverse=True)
    return above, all_items[:top_k]


def predict_soundscape(
    audio_path: str | Path,
    model: str = "perch_v2",
    granularity: str = "segment",
    root_dir: str | Path | None = None,
    observation_id: str | None = None,
) -> dict[str, Any]:
    """Run Stage 8C soundscape classification on an audio file."""
    if model not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model '{model}'. Choose from {SUPPORTED_MODELS}.")
    if granularity not in SUPPORTED_GRANULARITIES:
        raise ValueError(f"Unsupported granularity '{granularity}'. Choose from {SUPPORTED_GRANULARITIES}.")

    path = Path(audio_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    root = Path(root_dir) if root_dir else PathManager.from_root().root
    bundle = load_audio_models(root_dir=root, load_backbones=False)
    metadata = bundle["metadata"]
    model_meta = metadata["models"][model]
    clf = bundle[model]
    species_details = metadata["species_details"]
    seg_thresh = float(model_meta["thresholds"]["segment"])
    rec_thresh = float(model_meta["thresholds"]["recording"])

    audio, sr = _safe_read_audio(path)
    duration_s = round(len(audio) / float(sr), 3) if sr > 0 else 0.0
    windows = _slice_5s_windows(audio, sr)
    embs = _encode_windows(model, windows, sr, root)

    expected_dim = int(model_meta["embedding_dim"])
    if embs.shape[1] != expected_dim:
        raise RuntimeError(f"Embedding dimension mismatch: expected {expected_dim}, got {embs.shape[1]}")

    seg_probs = np.asarray(clf.predict_proba(embs), dtype=np.float32)
    rec_probs = seg_probs.max(axis=0)

    segments_out: list[dict[str, Any]] = []
    if granularity == "segment":
        for i, w in enumerate(windows):
            pred_sp, top_sp = _format_species_preds(seg_probs[i], seg_thresh, species_details)
            segments_out.append({
                "segment_index": w["segment_index"],
                "start_time_s": w["start_time_s"],
                "end_time_s": w["end_time_s"],
                "duration_s": w["duration_s"],
                "predicted_species": pred_sp,
                "top_predictions": top_sp,
                "probabilities": {
                    species_details[j]["ebird_code"]: round(float(seg_probs[i, j]), 4)
                    for j in range(len(species_details))
                },
            })

    rec_pred_sp, rec_top_sp = _format_species_preds(rec_probs, rec_thresh, species_details)
    return {
        "model": model,
        "backbone_version": model_meta["backbone_version"],
        "artifact_version": metadata["artifact_version"],
        "granularity": granularity,
        "recording_filename": path.name,
        "observation_id": observation_id,
        "sample_rate_hz": int(sr),
        "duration_s": duration_s,
        "num_valid_segments": len(windows),
        "thresholds_used": {"segment": seg_thresh, "recording": rec_thresh},
        "segments": segments_out,
        "recording_predictions": {
            "aggregation": model_meta["recording_aggregation"],
            "predicted_species": rec_pred_sp,
            "top_predictions": rec_top_sp,
            "probabilities": {
                species_details[j]["ebird_code"]: round(float(rec_probs[j]), 4)
                for j in range(len(species_details))
            },
        },
        "disclaimer": SCIENTIFIC_DISCLAIMER,
    }


def predict_perch_audio(
    audio_path: str | Path,
    granularity: str = "segment",
    root_dir: str | Path | None = None,
) -> dict[str, Any]:
    return predict_soundscape(audio_path, model="perch_v2", granularity=granularity, root_dir=root_dir)


def predict_birdnet_audio(
    audio_path: str | Path,
    granularity: str = "segment",
    root_dir: str | Path | None = None,
) -> dict[str, Any]:
    return predict_soundscape(audio_path, model="birdnet_v3", granularity=granularity, root_dir=root_dir)
