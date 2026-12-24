"""BirdNET 3.0 audio embedding, prediction, and baseline classification pipeline.

Phase C of Stage 2:
- Reads Stage 1 audio split manifests (``datasets/splits/audio_{train,validation,test}.csv``).
- Never mixes original recordings and MP3 derivatives across splits.
- Runs basic audio quality & silence checks (duration, RMS energy, clipping).
- Extracts BirdNET 3.0 species predictions via ``predict()`` and 1,280-dim
  segment embeddings via ``encode()``, preserving recording IDs, source IDs,
  segment timestamps, and model version.
- Evaluates a lightweight classifier on pooled recording embeddings ONLY for
  species with sufficient representation across train, validation, and test splits.
"""

from __future__ import annotations

import csv
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from src.evaluation.classification_metrics import compute_classification_metrics
from src.evaluation.evaluation_report import save_evaluation_report
from src.utils.logging_config import get_logger
from src.utils.path_manager import PathManager

logger = get_logger("training.birdnet_baseline")


def load_audio_split_rows(split_csv: Path) -> list[dict[str, str]]:
    with Path(split_csv).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _safe_read_audio(audio_path: Path) -> tuple[np.ndarray, int]:
    """Read audio into mono float32 array, recovering valid frames on trailing frame errors."""
    try:
        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    except Exception:
        chunks: list[np.ndarray] = []
        with sf.SoundFile(str(audio_path)) as fh:
            sr = int(fh.samplerate)
            while True:
                try:
                    chunk = fh.read(4096, dtype="float32", always_2d=False)
                    if len(chunk) == 0:
                        break
                    chunks.append(chunk)
                except Exception:
                    break
        if not chunks:
            raise
        data = np.concatenate(chunks, axis=0)
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    return np.ascontiguousarray(data, dtype=np.float32), int(sr)


def check_audio_quality(
    audio_path: Path,
    min_duration_s: float = 2.0,
    silence_rms_threshold: float = 1e-4,
    clipping_threshold: float = 0.01,
) -> dict[str, Any]:
    """Run basic duration, silence (RMS), and clipping checks on a readable audio file."""
    info: dict[str, Any] = {
        "readable": False,
        "sample_rate_hz": None,
        "duration_s": None,
        "rms": None,
        "clipping_ratio": None,
        "flags": [],
    }
    try:
        data, sr = _safe_read_audio(audio_path)
        dur = float(len(data) / sr) if sr > 0 else 0.0
        rms = float(np.sqrt(np.mean(np.square(data)))) if len(data) > 0 else 0.0
        clip_ratio = float(np.mean(np.abs(data) >= 0.999)) if len(data) > 0 else 0.0

        flags: list[str] = []
        if dur < min_duration_s:
            flags.append("short_lt_2s")
        if rms < silence_rms_threshold:
            flags.append("near_silent")
        if clip_ratio >= clipping_threshold:
            flags.append("high_clipping")

        info.update(
            {
                "readable": True,
                "sample_rate_hz": int(sr),
                "duration_s": round(dur, 3),
                "rms": round(rms, 6),
                "clipping_ratio": round(clip_ratio, 6),
                "flags": flags,
            }
        )
    except Exception as exc:
        info["flags"] = [f"unreadable:{type(exc).__name__}"]
    return info


def pool_recording_embedding(
    segment_embeddings: np.ndarray,
    masked: np.ndarray | None = None,
) -> np.ndarray:
    """Mean-pool unmasked segment embeddings and L2-normalize."""
    if segment_embeddings.ndim != 2 or len(segment_embeddings) == 0:
        raise ValueError(f"Expected 2D non-empty segment embeddings, got {segment_embeddings.shape}")
    if masked is not None and len(masked) == len(segment_embeddings):
        m_arr = np.asarray(masked, dtype=bool)
        if m_arr.ndim == 2:
            m_arr = np.all(m_arr, axis=1)
        valid = segment_embeddings[~m_arr]
        if len(valid) == 0:
            valid = segment_embeddings
    else:
        valid = segment_embeddings
    pooled = np.mean(valid, axis=0, keepdims=True).astype(np.float32)
    return normalize(pooled, norm="l2", axis=1)[0]


def train_and_evaluate_audio_classifier(
    train_emb: np.ndarray,
    train_species: np.ndarray,
    val_emb: np.ndarray,
    val_species: np.ndarray,
    test_emb: np.ndarray,
    test_species: np.ndarray,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Evaluate only species present in train, validation, and test splits."""
    eval_species = sorted(
        set(train_species.tolist()) & set(val_species.tolist()) & set(test_species.tolist())
    )
    if len(eval_species) < 2:
        raise ValueError(f"Need >= 2 species across all splits for evaluation, found {eval_species}")

    cls_to_idx = {c: i for i, c in enumerate(eval_species)}

    def _filter(emb: np.ndarray, sp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mask = np.array([s in cls_to_idx for s in sp], dtype=bool)
        y = np.array([cls_to_idx[s] for s in sp[mask]], dtype=np.int64)
        return emb[mask], y

    x_tr, y_tr = _filter(train_emb, train_species)
    x_va, y_va = _filter(val_emb, val_species)
    x_te, y_te = _filter(test_emb, test_species)

    best_clf: LogisticRegression | None = None
    best_cfg: dict[str, Any] = {}
    best_val_m: dict[str, Any] = {}
    best_score = (-1.0, -1.0)
    search_results: list[dict[str, Any]] = []

    for c_val in (0.1, 1.0, 5.0, 10.0):
        for cw in (None, "balanced"):
            clf = LogisticRegression(C=c_val, class_weight=cw, max_iter=1000, random_state=random_seed)
            clf.fit(x_tr, y_tr)
            vp = clf.predict(x_va)
            vprob = clf.predict_proba(x_va)
            vm = compute_classification_metrics(y_va, vp, class_names=eval_species, y_prob=vprob)
            score = (vm["macro_f1"], vm["accuracy"])
            search_results.append(
                {
                    "C": c_val,
                    "class_weight": str(cw),
                    "val_accuracy": vm["accuracy"],
                    "val_macro_f1": vm["macro_f1"],
                }
            )
            if score > best_score:
                best_score = score
                best_clf = clf
                best_cfg = {"C": c_val, "class_weight": cw}
                best_val_m = vm

    assert best_clf is not None
    tp = best_clf.predict(x_te)
    tprob = best_clf.predict_proba(x_te)
    test_m = compute_classification_metrics(y_te, tp, class_names=eval_species, y_prob=tprob)

    return {
        "classifier": best_clf,
        "evaluated_species": eval_species,
        "excluded_low_sample_species": sorted(set(train_species.tolist()) - set(eval_species)),
        "best_hyperparams": best_cfg,
        "validation_search": search_results,
        "validation_metrics": best_val_m,
        "test_metrics": test_m,
    }


def _resolve_readable_audio_path(root: Path, row: dict[str, str]) -> tuple[Path, str]:
    """Prefer original audio; fall back to same-row derived MP3 only if unreadable."""
    orig = root / row["relative_audio_path"]
    q_orig = check_audio_quality(orig)
    if q_orig["readable"]:
        return orig, "original"
    mp3_rel = (row.get("derived_mp3_relative_path") or "").strip()
    if mp3_rel:
        mp3_path = root / mp3_rel
        if mp3_path.exists():
            return mp3_path, "same_split_derived_mp3_fallback"
    return orig, "original"


def run_birdnet_baseline(
    root_dir: str | Path | None = None,
    backend: str = "pb",
    device: str = "CPU",
    random_seed: int = 42,
) -> dict[str, Any]:
    """Run BirdNET 3.0 predict() & encode(), persist embeddings, and evaluate."""
    import birdnet

    pm = PathManager.from_root(root_dir)
    model = birdnet.load("acoustic", "3.0", backend, precision="fp32")

    emb_dir = pm.processed_dir / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)

    split_outputs: dict[str, dict[str, Any]] = {}
    prediction_rows: list[dict[str, Any]] = []
    quality_rows: list[dict[str, Any]] = []

    for split_name in ("train", "validation", "test"):
        rows = load_audio_split_rows(pm.splits_dir / f"audio_{split_name}.csv")
        resolved_paths: list[Path] = []
        path_roles: list[str] = []
        for r in rows:
            p, role = _resolve_readable_audio_path(pm.root, r)
            resolved_paths.append(p)
            path_roles.append(role)
            q = check_audio_quality(p)
            quality_rows.append(
                {
                    "audio_id": r["audio_id"],
                    "split": split_name,
                    "species_id": r["species_id"],
                    "path_role": role,
                    "readable": q["readable"],
                    "duration_s": q["duration_s"],
                    "rms": q["rms"],
                    "clipping_ratio": q["clipping_ratio"],
                    "flags": ";".join(q["flags"]),
                }
            )

        t0 = time.perf_counter()
        used_array_fallback = False
        try:
            enc_res = model.encode(resolved_paths, device=device, batch_size=16)
            pred_res = model.predict(
                resolved_paths,
                top_k=5,
                default_confidence_threshold=0.05,
                device=device,
                batch_size=16,
            )
        except RuntimeError as exc:
            if "LibsndfileError" not in str(exc):
                raise
            logger.warning("Chunked file read failed on %s split (%s); using in-memory array fallback", split_name, exc)
            used_array_fallback = True
            arrays: list[tuple[np.ndarray, int]] = []
            for p in resolved_paths:
                data, sr = _safe_read_audio(p)
                arrays.append((data, sr))
            enc_res = model.encode_arrays(arrays, device=device, batch_size=16)
            pred_res = model.predict_arrays(
                arrays,
                top_k=5,
                default_confidence_threshold=0.05,
                device=device,
                batch_size=16,
            )
        elapsed_s = round(time.perf_counter() - t0, 3)

        # Extract per-recording pooled 1280-dim embeddings
        pooled_list: list[np.ndarray] = []
        valid_mask: list[bool] = []
        seg_dur = float(enc_res.segment_duration_s)
        hop_dur = float(enc_res.hop_duration_s)

        for i, r in enumerate(rows):
            seg_emb = np.asarray(enc_res.embeddings[i], dtype=np.float32)
            seg_mask = np.asarray(enc_res.embeddings_masked[i], dtype=bool)
            if np.all(seg_mask):
                pooled_list.append(np.zeros((int(enc_res.emb_dim),), dtype=np.float32))
                valid_mask.append(False)
            else:
                pooled_list.append(pool_recording_embedding(seg_emb, seg_mask))
                valid_mask.append(True)

        embs = np.vstack(pooled_list) if pooled_list else np.zeros((0, int(enc_res.emb_dim)), dtype=np.float32)
        np.savez_compressed(
            emb_dir / f"birdnet_v3_audio_{split_name}.npz",
            embeddings=embs,
            audio_ids=np.array([r["audio_id"] for r in rows]),
            species_ids=np.array([r["species_id"] for r in rows]),
            recording_or_obs_ids=np.array([r.get("recording_or_obs_id", "") for r in rows]),
            external_inat_obs_ids=np.array([r.get("external_inat_obs_id", "") for r in rows]),
            valid_mask=np.array(valid_mask, dtype=bool),
        )

        # Record segment-level predict() outputs with timestamps and provenance
        pred_df = pred_res.to_dataframe()
        input_to_row = {str(p.resolve()): r for p, r in zip(resolved_paths, rows)}
        for _, prow in pred_df.iterrows():
            if used_array_fallback:
                inp_val = prow.get("input", 0)
                idx = int(inp_val) if str(inp_val).isdigit() else 0
                meta = rows[idx] if 0 <= idx < len(rows) else {}
            else:
                inp_str = str(Path(str(prow["input"])).resolve())
                meta = input_to_row.get(inp_str, {})
            prediction_rows.append(
                {
                    "audio_id": meta.get("audio_id", ""),
                    "split": split_name,
                    "true_species_id": meta.get("species_id", ""),
                    "true_scientific_name": meta.get("scientific_name", ""),
                    "recording_or_obs_id": meta.get("recording_or_obs_id", ""),
                    "external_inat_obs_id": meta.get("external_inat_obs_id", ""),
                    "dataset_source": meta.get("dataset_source", ""),
                    "start_time_s": float(prow["start_time"]),
                    "end_time_s": float(prow["end_time"]),
                    "predicted_species": str(prow["species_name"]),
                    "confidence": round(float(prow["confidence"]), 4),
                    "model_version": str(pred_res.model_version),
                }
            )

        split_outputs[split_name] = {
            "embeddings": embs,
            "species_ids": np.array([r["species_id"] for r in rows]),
            "valid_mask": np.array(valid_mask, dtype=bool),
            "elapsed_seconds": elapsed_s,
            "emb_dim": int(enc_res.emb_dim),
            "segment_duration_s": seg_dur,
            "hop_duration_s": hop_dur,
            "model_version": str(enc_res.model_version),
            "unprocessable_count": len(enc_res.unprocessable_inputs())
            if callable(enc_res.unprocessable_inputs)
            else len(enc_res.unprocessable_inputs),
        }

    # Persist segment predictions & quality audit CSVs
    pred_csv = pm.reports_dir / "birdnet_v3_segment_predictions.csv"
    pred_csv.parent.mkdir(parents=True, exist_ok=True)
    if prediction_rows:
        with pred_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(prediction_rows[0].keys()))
            w.writeheader()
            w.writerows(prediction_rows)

    qual_csv = pm.reports_dir / "birdnet_v3_audio_quality.csv"
    if quality_rows:
        with qual_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(quality_rows[0].keys()))
            w.writeheader()
            w.writerows(quality_rows)

    # Filter to valid encoded recordings for downstream classifier evaluation
    tr_m = split_outputs["train"]["valid_mask"]
    va_m = split_outputs["validation"]["valid_mask"]
    te_m = split_outputs["test"]["valid_mask"]

    clf_res = train_and_evaluate_audio_classifier(
        train_emb=split_outputs["train"]["embeddings"][tr_m],
        train_species=split_outputs["train"]["species_ids"][tr_m],
        val_emb=split_outputs["validation"]["embeddings"][va_m],
        val_species=split_outputs["validation"]["species_ids"][va_m],
        test_emb=split_outputs["test"]["embeddings"][te_m],
        test_species=split_outputs["test"]["species_ids"][te_m],
        random_seed=random_seed,
    )

    pm.models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = pm.models_dir / "birdnet_v3_audio_classifier.pkl"
    with ckpt_path.open("wb") as fh:
        pickle.dump(
            {
                "model_version": split_outputs["train"]["model_version"],
                "backend": backend,
                "embedding_dim": split_outputs["train"]["emb_dim"],
                "evaluated_species": clf_res["evaluated_species"],
                "best_hyperparams": clf_res["best_hyperparams"],
                "classifier": clf_res["classifier"],
            },
            fh,
        )

    report: dict[str, Any] = {
        "model_version": split_outputs["train"]["model_version"],
        "backend": backend,
        "device": device,
        "embedding_dim": split_outputs["train"]["emb_dim"],
        "total_predictions_logged": len(prediction_rows),
        "quality_flags_summary": {
            "total_checked": len(quality_rows),
            "flagged_count": sum(1 for q in quality_rows if q["flags"]),
        },
        "extraction_stats": {
            s: {
                "num_recordings": int(len(split_outputs[s]["embeddings"])),
                "valid_encoded": int(np.sum(split_outputs[s]["valid_mask"])),
                "unprocessable": split_outputs[s]["unprocessable_count"],
                "elapsed_seconds": split_outputs[s]["elapsed_seconds"],
            }
            for s in ("train", "validation", "test")
        },
        "evaluated_species": clf_res["evaluated_species"],
        "excluded_low_sample_species": clf_res["excluded_low_sample_species"],
        "best_hyperparams": clf_res["best_hyperparams"],
        "validation_metrics": clf_res["validation_metrics"],
        "test_metrics": clf_res["test_metrics"],
        "checkpoint_path": pm.relative_posix(ckpt_path),
    }

    save_evaluation_report(
        report,
        json_path=pm.reports_dir / "birdnet_audio_eval_report.json",
        md_path=pm.reports_dir / "birdnet_audio_eval_report.md",
        title="BirdNET 3.0 Audio Baseline Evaluation",
    )
    return report
