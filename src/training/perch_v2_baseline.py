"""Perch v2 bioacoustic embedding extraction and controlled baseline evaluation.

Phase B & C of Stage 5:
- Reuses Stage 1 audio split manifests (``datasets/splits/audio_{train,validation,test}.csv``).
- Never mixes original recordings and MP3 derivatives across splits.
- Never modifies existing BirdNET 3.0 embeddings or evaluation reports.
- Extracts 1,536-dim Perch v2 embeddings (32 kHz, 5.0 s segments) and
  sigmoid-calibrated species predictions via ``birdnet.load_perch_v2()``.
- Trains and evaluates a lightweight LogisticRegression classifier using the exact
  same validation-selection protocol as BirdNET 3.0 on the 4 sufficient-sample species.
"""

from __future__ import annotations

import csv
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.evaluation_report import save_evaluation_report
from src.training.birdnet_baseline import (
    _resolve_readable_audio_path,
    _safe_read_audio,
    load_audio_split_rows,
    pool_recording_embedding,
    train_and_evaluate_audio_classifier,
)
from src.utils.logging_config import get_logger
from src.utils.path_manager import PathManager

logger = get_logger("training.perch_v2_baseline")


def run_perch_v2_baseline(
    root_dir: str | Path | None = None,
    device: str = "CPU",
    random_seed: int = 42,
) -> dict[str, Any]:
    """Run Perch v2 encode() & predict(), persist 1,536-dim embeddings, and evaluate."""
    import birdnet

    pm = PathManager.from_root(root_dir)
    model = birdnet.load_perch_v2(device=device)

    emb_dir = pm.processed_dir / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)

    split_outputs: dict[str, dict[str, Any]] = {}
    prediction_rows: list[dict[str, Any]] = []

    for split_name in ("train", "validation", "test"):
        rows = load_audio_split_rows(pm.splits_dir / f"audio_{split_name}.csv")
        resolved_paths: list[Path] = []
        for r in rows:
            p, _ = _resolve_readable_audio_path(pm.root, r)
            resolved_paths.append(p)

        t0 = time.perf_counter()
        used_array_fallback = False
        try:
            enc_res = model.encode(resolved_paths, device=device, batch_size=8)
            pred_res = model.predict(
                resolved_paths,
                top_k=5,
                apply_sigmoid=True,
                default_confidence_threshold=0.05,
                device=device,
                batch_size=8,
            )
        except RuntimeError as exc:
            if "LibsndfileError" not in str(exc):
                raise
            logger.warning("Chunked file read failed on %s split (%s); using in-memory array fallback", split_name, exc)
            used_array_fallback = True
            arrays = [_safe_read_audio(p) for p in resolved_paths]
            enc_res = model.encode_arrays(arrays, device=device, batch_size=8)
            pred_res = model.predict_arrays(
                arrays,
                top_k=5,
                apply_sigmoid=True,
                default_confidence_threshold=0.05,
                device=device,
                batch_size=8,
            )
        elapsed_s = round(time.perf_counter() - t0, 3)

        pooled_list: list[np.ndarray] = []
        valid_mask: list[bool] = []
        emb_dim = int(enc_res.emb_dim)

        for i in range(len(rows)):
            seg_emb = np.asarray(enc_res.embeddings[i], dtype=np.float32)
            seg_mask = np.asarray(enc_res.embeddings_masked[i], dtype=bool)
            if np.all(seg_mask):
                pooled_list.append(np.zeros((emb_dim,), dtype=np.float32))
                valid_mask.append(False)
            else:
                pooled_list.append(pool_recording_embedding(seg_emb, seg_mask))
                valid_mask.append(True)

        embs = np.vstack(pooled_list) if pooled_list else np.zeros((0, emb_dim), dtype=np.float32)
        np.savez_compressed(
            emb_dir / f"perch_v2_audio_{split_name}.npz",
            embeddings=embs,
            audio_ids=np.array([r["audio_id"] for r in rows]),
            species_ids=np.array([r["species_id"] for r in rows]),
            recording_or_obs_ids=np.array([r.get("recording_or_obs_id", "") for r in rows]),
            external_inat_obs_ids=np.array([r.get("external_inat_obs_id", "") for r in rows]),
            valid_mask=np.array(valid_mask, dtype=bool),
        )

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

        unproc = enc_res.unprocessable_inputs() if callable(enc_res.unprocessable_inputs) else enc_res.unprocessable_inputs
        split_outputs[split_name] = {
            "embeddings": embs,
            "species_ids": np.array([r["species_id"] for r in rows]),
            "valid_mask": np.array(valid_mask, dtype=bool),
            "elapsed_seconds": elapsed_s,
            "emb_dim": emb_dim,
            "segment_duration_s": float(enc_res.segment_duration_s),
            "sample_rate_hz": int(model.get_sample_rate()),
            "model_version": str(enc_res.model_version),
            "unprocessable_count": len(unproc),
        }

    pred_csv = pm.reports_dir / "perch_v2_segment_predictions.csv"
    pred_csv.parent.mkdir(parents=True, exist_ok=True)
    if prediction_rows:
        with pred_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(prediction_rows[0].keys()))
            w.writeheader()
            w.writerows(prediction_rows)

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
    ckpt_path = pm.models_dir / "perch_v2_audio_classifier.pkl"
    with ckpt_path.open("wb") as fh:
        pickle.dump(
            {
                "model_version": split_outputs["train"]["model_version"],
                "backend": "pb",
                "embedding_dim": split_outputs["train"]["emb_dim"],
                "evaluated_species": clf_res["evaluated_species"],
                "best_hyperparams": clf_res["best_hyperparams"],
                "classifier": clf_res["classifier"],
            },
            fh,
        )

    report: dict[str, Any] = {
        "model_version": split_outputs["train"]["model_version"],
        "backend": "pb (TensorFlow SavedModel)",
        "device": device,
        "sample_rate_hz": split_outputs["train"]["sample_rate_hz"],
        "segment_duration_s": split_outputs["train"]["segment_duration_s"],
        "embedding_dim": split_outputs["train"]["emb_dim"],
        "total_predictions_logged": len(prediction_rows),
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
        json_path=pm.reports_dir / "perch_v2_audio_eval_report.json",
        md_path=pm.reports_dir / "perch_v2_audio_eval_report.md",
        title="Perch v2 Audio Baseline Evaluation",
    )
    return report
