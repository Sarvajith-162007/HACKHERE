"""Stage 7: Dual-Model Expanded Audio Evaluation (BirdNET 3.0 + Perch v2),
Expanded Novelty Analysis, and 23-Observation Multimodal Inference.

Never overwrites Stage 1–6 artifacts. Keeps BirdNET (1,280-dim) and Perch v2
(1,536-dim) feature spaces strictly separate.
"""

from __future__ import annotations

import csv
import json
import pickle
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.audio_model_comparison import compute_representation_separability
from src.evaluation.evaluation_report import save_evaluation_report
from src.evaluation.novelty_clustering import run_hdbscan_clustering
from src.evaluation.novelty_scorer import ReferenceNoveltyModel
from src.evaluation.quality_gates import assess_audio_quality
from src.training.birdnet_baseline import (
    _resolve_readable_audio_path,
    _safe_read_audio,
    load_audio_split_rows,
    pool_recording_embedding,
    train_and_evaluate_audio_classifier,
)
from src.utils.path_manager import PathManager


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _extract_model_splits(
    model: Any,
    model_key: str,
    pm: PathManager,
    apply_sigmoid: bool,
    batch_size: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    p7_splits = pm.datasets_dir / "phase7" / "splits"
    emb_dir = pm.datasets_dir / "phase7" / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)

    split_outputs: dict[str, dict[str, Any]] = {}
    per_obs_preds: dict[str, dict[str, Any]] = {}

    for split_name in ("train", "validation", "test"):
        rows = load_audio_split_rows(p7_splits / f"expanded_audio_{split_name}.csv")
        resolved_paths = []
        for r in rows:
            p = _resolve_readable_audio_path(pm.root, r)[0]
            if p.suffix.lower() not in (".wav", ".mp3", ".flac", ".ogg") and r.get("derived_mp3_relative_path"):
                p = pm.root / r["derived_mp3_relative_path"]
            resolved_paths.append(p)

        t0 = time.perf_counter()
        used_array_fallback = False
        try:
            enc_res = model.encode(resolved_paths, device="CPU", batch_size=batch_size)
            pred_res = model.predict(
                resolved_paths,
                top_k=3,
                apply_sigmoid=apply_sigmoid,
                default_confidence_threshold=0.05,
                device="CPU",
                batch_size=batch_size,
            )
        except RuntimeError as exc:
            if "LibsndfileError" not in str(exc):
                raise
            used_array_fallback = True
            arrays = [_safe_read_audio(p) for p in resolved_paths]
            enc_res = model.encode_arrays(arrays, device="CPU", batch_size=batch_size)
            pred_res = model.predict_arrays(
                arrays,
                top_k=3,
                apply_sigmoid=apply_sigmoid,
                default_confidence_threshold=0.05,
                device="CPU",
                batch_size=batch_size,
            )
        elapsed_s = round(time.perf_counter() - t0, 3)

        emb_dim = int(enc_res.emb_dim)
        pooled_list: list[np.ndarray] = []
        valid_mask: list[bool] = []
        for i in range(len(rows)):
            seg_emb = np.asarray(enc_res.embeddings[i], dtype=np.float32)
            seg_mask = np.asarray(enc_res.embeddings_masked[i], dtype=bool)
            if np.all(seg_mask):
                pooled_list.append(np.zeros((emb_dim,), dtype=np.float32))
                valid_mask.append(False)
            else:
                pooled_list.append(pool_recording_embedding(seg_emb, seg_mask))
                valid_mask.append(True)

        embs = np.vstack(pooled_list)
        np.savez_compressed(
            emb_dir / f"{model_key}_expanded_{split_name}.npz",
            embeddings=embs,
            audio_ids=np.array([r["audio_id"] for r in rows]),
            species_ids=np.array([r["species_id"] for r in rows]),
            external_inat_obs_ids=np.array([r.get("external_inat_obs_id", "") for r in rows]),
            valid_mask=np.array(valid_mask, dtype=bool),
        )

        # Capture top-1 segment prediction per audio_id
        pred_df = pred_res.to_dataframe()
        input_to_aid = {str(p.resolve()): r["audio_id"] for p, r in zip(resolved_paths, rows)}
        for _, prow in pred_df.iterrows():
            if used_array_fallback:
                iv = prow.get("input", 0)
                idx = int(iv) if str(iv).isdigit() else 0
                aid = rows[idx]["audio_id"] if 0 <= idx < len(rows) else ""
            else:
                aid = input_to_aid.get(str(Path(str(prow["input"])).resolve()), "")
            conf = float(prow["confidence"])
            if aid and (aid not in per_obs_preds or conf > per_obs_preds[aid]["confidence"]):
                per_obs_preds[aid] = {
                    "top_segment_species": str(prow["species_name"]),
                    "confidence": round(conf, 4),
                    "model_version": str(pred_res.model_version),
                }

        split_outputs[split_name] = {
            "rows": rows,
            "paths": resolved_paths,
            "embeddings": embs,
            "species_ids": np.array([r["species_id"] for r in rows]),
            "valid_mask": np.array(valid_mask, dtype=bool),
            "elapsed_seconds": elapsed_s,
            "emb_dim": emb_dim,
            "model_version": str(enc_res.model_version),
        }
    return split_outputs, per_obs_preds


def _run_expanded_novelty(
    model_key: str,
    split_outputs: dict[str, dict[str, Any]],
    clf_res: dict[str, Any],
) -> dict[str, Any]:
    eval_cls = clf_res["evaluated_species"]
    clf = clf_res["classifier"]

    tr = split_outputs["train"]
    va = split_outputs["validation"]
    te = split_outputs["test"]

    tr_mask = np.array([s in eval_cls for s in tr["species_ids"]], dtype=bool)
    va_mask = np.array([s in eval_cls for s in va["species_ids"]], dtype=bool)

    ref = ReferenceNoveltyModel(f"{model_key}_expanded").fit(
        tr["embeddings"][tr_mask], tr["species_ids"][tr_mask]
    )

    va_qas = []
    for i, p in enumerate(va["paths"]):
        if va_mask[i]:
            va_qas.append(assess_audio_quality(p, embedding=va["embeddings"][i], valid_encoded=bool(va["valid_mask"][i])).to_dict())

    thresholds = ref.calibrate_thresholds(
        va["embeddings"][va_mask],
        clf,
        eval_cls,
        val_quality_passed=[q["passed"] for q in va_qas],
    )

    te_qas = [
        assess_audio_quality(p, embedding=te["embeddings"][i], valid_encoded=bool(te["valid_mask"][i])).to_dict()
        for i, p in enumerate(te["paths"])
    ]
    te_triage = ref.triage(te["embeddings"], clf, eval_cls, te_qas)
    te_counts = Counter(r["triage_state"] for r in te_triage)

    hdb = run_hdbscan_clustering(
        te["embeddings"],
        [r["audio_id"] for r in te["rows"]],
        modality=f"{model_key}_expanded_test",
        min_cluster_size=3,
        min_samples=2,
        metadata_rows=te_triage,
    )

    return {
        "thresholds": thresholds.to_dict(),
        "test_triage_counts": dict(te_counts),
        "test_false_unfamiliar_rate": round(te_counts.get("potentially_unfamiliar_biological", 0) / max(len(te_triage), 1), 4),
        "test_quality_rejected_count": te_counts.get("poor_quality_or_noise", 0),
        "separability_test_8spp": compute_representation_separability(te["embeddings"], te["species_ids"]),
        "hdbscan_test": {k: v for k, v in hdb.items() if k != "labels"},
    }


def _score_23_paired_visual(pm: PathManager) -> dict[str, dict[str, Any]]:
    """Run frozen DINOv2 + Stage 2 animal classifier on the 22 Stage 6 + 1 Stage 1 paired images."""
    import timm
    import torch
    from PIL import Image
    from sklearn.preprocessing import normalize

    with (pm.models_dir / "dinov2_vits14_animals_classifier.pkl").open("rb") as fh:
        ckpt = pickle.load(fh)
    clf = ckpt["classifier"]
    cls_names = ckpt["class_names"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(ckpt["model_name"], pretrained=True, num_classes=0, img_size=224).to(device)
    model.eval()
    cfg = timm.data.resolve_model_data_config(model)
    cfg["input_size"] = (3, 224, 224)
    transform = timm.data.create_transform(**cfg, is_training=False)

    paired_items: list[tuple[str, Path]] = []
    # Stage 1 paired obs: iNat 148511144
    for r in _read_csv(pm.image_records_csv):
        if r.get("original_observation_id") == "148511144":
            paired_items.append(("148511144", pm.root / r["relative_image_path"]))
            break
    # Stage 6 paired obs
    for r in _read_csv(pm.datasets_dir / "phase6" / "multimodal_observations.csv"):
        if r.get("has_image") == "True" and r.get("image_relative_path"):
            paired_items.append((r["source_observation_id"], pm.root / r["image_relative_path"]))

    results: dict[str, dict[str, Any]] = {}
    for obs_id, img_path in paired_items:
        if not img_path.exists():
            continue
        with Image.open(img_path) as im:
            tensor = transform(im.convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            feat = model(tensor).float().cpu().numpy()
        emb = normalize(feat, norm="l2", axis=1)
        probs = clf.predict_proba(emb)[0]
        top_idx = int(np.argmax(probs))
        results[obs_id] = {
            "model": "DINOv2 vit_small (Stage 2 animal classifier)",
            "predicted_known_class": cls_names[top_idx],
            "top1_prob": round(float(probs[top_idx]), 4),
            "note": "Predicted against Stage 2 18-species animal reference (not trained on Stage 6-only species).",
        }
    return results


def run_stage7_dual_audio_eval(root_dir: str | Path | None = None) -> dict[str, Any]:
    """Run BirdNET 3.0 & Perch v2 on Stage 7 expanded splits and score 23 paired obs."""
    import birdnet

    pm = PathManager.from_root(root_dir)
    p7_models = pm.datasets_dir / "phase7" / "models"
    p7_models.mkdir(parents=True, exist_ok=True)

    bn_model = birdnet.load("acoustic", "3.0", "pt", precision="fp32")
    bn_splits, bn_seg_preds = _extract_model_splits(bn_model, "birdnet_v3", pm, apply_sigmoid=True, batch_size=16)
    bn_clf = train_and_evaluate_audio_classifier(
        bn_splits["train"]["embeddings"][bn_splits["train"]["valid_mask"]],
        bn_splits["train"]["species_ids"][bn_splits["train"]["valid_mask"]],
        bn_splits["validation"]["embeddings"][bn_splits["validation"]["valid_mask"]],
        bn_splits["validation"]["species_ids"][bn_splits["validation"]["valid_mask"]],
        bn_splits["test"]["embeddings"][bn_splits["test"]["valid_mask"]],
        bn_splits["test"]["species_ids"][bn_splits["test"]["valid_mask"]],
    )
    bn_nov = _run_expanded_novelty("birdnet_v3", bn_splits, bn_clf)

    pv_model = birdnet.load_perch_v2(device="CPU")
    pv_splits, pv_seg_preds = _extract_model_splits(pv_model, "perch_v2", pm, apply_sigmoid=True, batch_size=8)
    pv_clf = train_and_evaluate_audio_classifier(
        pv_splits["train"]["embeddings"][pv_splits["train"]["valid_mask"]],
        pv_splits["train"]["species_ids"][pv_splits["train"]["valid_mask"]],
        pv_splits["validation"]["embeddings"][pv_splits["validation"]["valid_mask"]],
        pv_splits["validation"]["species_ids"][pv_splits["validation"]["valid_mask"]],
        pv_splits["test"]["embeddings"][pv_splits["test"]["valid_mask"]],
        pv_splits["test"]["species_ids"][pv_splits["test"]["valid_mask"]],
    )
    pv_nov = _run_expanded_novelty("perch_v2", pv_splits, pv_clf)

    for key, clf_res, splits in (("birdnet_v3", bn_clf, bn_splits), ("perch_v2", pv_clf, pv_splits)):
        rep = {
            "model_version": splits["train"]["model_version"],
            "embedding_dim": splits["train"]["emb_dim"],
            "evaluated_species": clf_res["evaluated_species"],
            "excluded_low_sample_species": clf_res["excluded_low_sample_species"],
            "best_hyperparams": clf_res["best_hyperparams"],
            "validation_metrics": clf_res["validation_metrics"],
            "test_metrics": clf_res["test_metrics"],
            "extraction_seconds": {s: splits[s]["elapsed_seconds"] for s in ("train", "validation", "test")},
        }
        save_evaluation_report(
            rep,
            json_path=pm.reports_dir / f"stage7_{key}_expanded_report.json",
            md_path=pm.reports_dir / f"stage7_{key}_expanded_report.md",
            title=f"Stage 7 Expanded Audio Evaluation — {key}",
        )

    # Save novelty & comparison summaries
    novelty_summary = {
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "note": "No labelled unknown-species ground truth exists; false-unfamiliar rate is measured on known held-out test observations.",
        "birdnet_v3_expanded": bn_nov,
        "perch_v2_expanded": pv_nov,
    }
    (pm.reports_dir / "stage7_expanded_novelty_report.json").write_text(json.dumps(novelty_summary, indent=2), encoding="utf-8")

    comp = {
        "generated_at_utc": novelty_summary["generated_at_utc"],
        "evaluated_species_8way": bn_clf["evaluated_species"],
        "birdnet_v3": {
            "test_accuracy": bn_clf["test_metrics"]["accuracy"],
            "test_macro_f1": bn_clf["test_metrics"]["macro_f1"],
            "test_weighted_f1": bn_clf["test_metrics"]["weighted_f1"],
            "test_top3_accuracy": bn_clf["test_metrics"].get("top3_accuracy"),
            "per_class_test": bn_clf["test_metrics"]["per_class"],
            "novelty": bn_nov,
        },
        "perch_v2": {
            "test_accuracy": pv_clf["test_metrics"]["accuracy"],
            "test_macro_f1": pv_clf["test_metrics"]["macro_f1"],
            "test_weighted_f1": pv_clf["test_metrics"]["weighted_f1"],
            "test_top3_accuracy": pv_clf["test_metrics"].get("top3_accuracy"),
            "per_class_test": pv_clf["test_metrics"]["per_class"],
            "novelty": pv_nov,
        },
    }
    (pm.reports_dir / "stage7_dual_audio_comparison.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")

    # Paired 23 multimodal predictions (independent DINOv2 + BirdNET + Perch v2)
    vis_preds = _score_23_paired_visual(pm)
    paired_out: dict[str, Any] = {}
    all_rows_by_obs: dict[str, dict[str, str]] = {}
    for s in ("train", "validation", "test"):
        for r in bn_splits[s]["rows"]:
            if r.get("external_inat_obs_id"):
                all_rows_by_obs[r["external_inat_obs_id"]] = r

    for obs_id, vpred in vis_preds.items():
        r = all_rows_by_obs.get(obs_id, {})
        aid = r.get("audio_id", "")
        paired_out[obs_id] = {
            "shared_inat_observation_id": obs_id,
            "scientific_name": r.get("scientific_name", ""),
            "visual_prediction": vpred,
            "birdnet_v3_prediction": bn_seg_preds.get(aid),
            "perch_v2_prediction": pv_seg_preds.get(aid),
            "fusion_note": "Late evidence correlation only; modalities scored independently.",
        }
    (pm.datasets_dir / "phase7" / "multimodal_paired_predictions.json").write_text(
        json.dumps(paired_out, indent=2), encoding="utf-8"
    )
    return comp
