"""Cached read-only data service for Stage 4 Biodiversity Investigation Dashboard.

Loads precomputed Stage 2/3 artifacts once in memory without recomputing
embeddings, classifiers, or clustering on startup. Handles missing files,
missing modalities, and incomplete ecological metadata gracefully.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.dataset.taxonomy_mapper import make_species_id
from src.evaluation.ecological_correlator import EcologicalCorrelator
from src.utils.path_manager import PathManager


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _to_bool(val: Any) -> bool:
    return str(val).strip().lower() in ("true", "1", "yes")


def _to_float(val: Any) -> float | None:
    try:
        return float(val) if val not in (None, "") else None
    except ValueError:
        return None


def _to_int(val: Any) -> int | None:
    try:
        return int(float(val)) if val not in (None, "") else None
    except ValueError:
        return None


class InvestigationDataService:
    """In-memory indexed view over Stage 3 novelty, quality, cluster, and ecology outputs."""

    def __init__(self, root_dir: str | Path | None = None) -> None:
        self.pm = PathManager.from_root(root_dir)
        self.root = self.pm.root

        self.report_json: dict[str, Any] = {}
        self.observations: list[dict[str, Any]] = []
        self.obs_by_id: dict[str, dict[str, Any]] = {}
        self.image_meta: dict[str, dict[str, str]] = {}
        self.audio_meta: dict[str, dict[str, str]] = {}
        self.audio_quality: dict[str, dict[str, str]] = {}
        self.birdnet_segments: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.species_profiles: dict[str, dict[str, Any]] = {}
        self.correlator = EcologicalCorrelator(self.root)

        self._load_all()

    def _load_all(self) -> None:
        rep_path = self.pm.reports_dir / "stage3_novelty_report.json"
        if rep_path.exists():
            self.report_json = json.loads(rep_path.read_text(encoding="utf-8"))

        for row in _read_csv(self.pm.image_records_csv):
            if row.get("image_id"):
                self.image_meta[row["image_id"]] = row

        for split_name in ("train", "validation", "test"):
            for row in _read_csv(self.pm.splits_dir / f"audio_{split_name}.csv"):
                if row.get("audio_id"):
                    self.audio_meta[row["audio_id"]] = row

        for row in _read_csv(self.pm.reports_dir / "birdnet_v3_audio_quality.csv"):
            if row.get("audio_id"):
                self.audio_quality[row["audio_id"]] = row

        for row in _read_csv(self.pm.reports_dir / "birdnet_v3_segment_predictions.csv"):
            aid = row.get("audio_id")
            if aid:
                self.birdnet_segments[aid].append(
                    {
                        "start_time_s": _to_float(row.get("start_time_s")),
                        "end_time_s": _to_float(row.get("end_time_s")),
                        "predicted_species": row.get("predicted_species", ""),
                        "confidence": _to_float(row.get("confidence")),
                        "model_version": row.get("model_version", "3.0"),
                    }
                )

        prof_path = self.root / "datasets/text/species_profiles.jsonl"
        if prof_path.exists():
            with prof_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    sci = (obj.get("scientific_name") or "").strip()
                    if sci:
                        sp_id = make_species_id(sci)
                        if sp_id not in self.species_profiles:
                            self.species_profiles[sp_id] = obj

        # Load Stage 3 per-observation novelty CSVs (animals, plants, audio)
        modality_files = [
            ("visual_animals", "stage3_animals_novelty_results.csv"),
            ("visual_plants", "stage3_plants_novelty_results.csv"),
            ("audio_birdnet_v3", "stage3_audio_novelty_results.csv"),
        ]
        for modality, fn in modality_files:
            mod_thresholds = (
                self.report_json.get("modalities", {})
                .get(modality, {})
                .get("thresholds", {})
            )
            for row in _read_csv(self.pm.reports_dir / fn):
                obs_id = row["observation_id"]
                is_audio = modality == "audio_birdnet_v3"
                if is_audio:
                    am = self.audio_meta.get(obs_id, {})
                    aq = self.audio_quality.get(obs_id, {})
                    rel_path = am.get("relative_audio_path", "")
                    mp3_rel = am.get("derived_mp3_relative_path", "")
                    media_exists = bool(rel_path and (self.root / rel_path).exists())
                    mp3_exists = bool(mp3_rel and (self.root / mp3_rel).exists())
                    item: dict[str, Any] = {
                        "observation_id": obs_id,
                        "modality": modality,
                        "modality_type": "audio",
                        "source_observation_id": row.get("external_inat_obs_id") or row.get("recording_or_obs_id") or obs_id,
                        "recording_or_obs_id": row.get("recording_or_obs_id", ""),
                        "dataset_source": am.get("dataset_source", ""),
                        "licence": am.get("licence", ""),
                        "author": am.get("author", ""),
                        "true_species_id": row.get("true_species_id", ""),
                        "split": row.get("split", "test"),
                        "cluster_id": _to_int(row.get("cluster_id")),
                        "triage_state": row.get("triage_state", ""),
                        "quality_status": row.get("quality_status", ""),
                        "quality_reasons": [r for r in (row.get("quality_reasons") or "").split(";") if r],
                        "predicted_known_class": row.get("predicted_known_class", ""),
                        "nearest_prototype_class": row.get("nearest_prototype_class", ""),
                        "max_cosine_sim": _to_float(row.get("max_cosine_sim")),
                        "min_mahalanobis_dist": _to_float(row.get("min_mahalanobis_dist")),
                        "predictive_entropy": _to_float(row.get("predictive_entropy")),
                        "top1_prob": _to_float(row.get("top1_prob")),
                        "prob_margin": _to_float(row.get("prob_margin")),
                        "thresholds": mod_thresholds,
                        "explanation": row.get("explanation", ""),
                        "geo_linked": _to_bool(row.get("geo_linked")),
                        "raster_linked": _to_bool(row.get("raster_linked")),
                        "climate_linked": _to_bool(row.get("climate_linked")),
                        "globi_linked": _to_bool(row.get("globi_linked")),
                        "media_relative_path": rel_path,
                        "media_exists": media_exists,
                        "derived_mp3_relative_path": mp3_rel,
                        "derived_mp3_exists": mp3_exists,
                        "embedding_dim": 1280,
                        "model_version": "BirdNET v3.0",
                        "duration_s": _to_float(aq.get("duration_s") or am.get("duration_seconds")),
                        "rms": _to_float(aq.get("rms")),
                        "clipping_ratio": _to_float(aq.get("clipping_ratio")),
                        "quality_note": "Frame-RMS dynamic range (90th vs 10th percentile) is uncalibrated, not a calibrated SNR.",
                    }
                else:
                    im = self.image_meta.get(obs_id, {})
                    rel_path = im.get("relative_image_path", "")
                    media_exists = bool(rel_path and (self.root / rel_path).exists())
                    item = {
                        "observation_id": obs_id,
                        "modality": modality,
                        "modality_type": "visual",
                        "source_observation_id": row.get("original_observation_id") or im.get("original_observation_id") or obs_id,
                        "dataset_source": im.get("dataset_source", ""),
                        "licence": im.get("licence", ""),
                        "author": im.get("attribution", ""),
                        "latitude": _to_float(im.get("latitude")),
                        "longitude": _to_float(im.get("longitude")),
                        "observation_date": im.get("observation_date", ""),
                        "width": _to_int(im.get("width")),
                        "height": _to_int(im.get("height")),
                        "true_species_id": row.get("true_species_id", ""),
                        "split": row.get("split", "test"),
                        "cluster_id": _to_int(row.get("cluster_id")),
                        "triage_state": row.get("triage_state", ""),
                        "quality_status": row.get("quality_status", ""),
                        "quality_reasons": [r for r in (row.get("quality_reasons") or "").split(";") if r],
                        "predicted_known_class": row.get("predicted_known_class", ""),
                        "nearest_prototype_class": row.get("nearest_prototype_class", ""),
                        "max_cosine_sim": _to_float(row.get("max_cosine_sim")),
                        "min_mahalanobis_dist": _to_float(row.get("min_mahalanobis_dist")),
                        "predictive_entropy": _to_float(row.get("predictive_entropy")),
                        "top1_prob": _to_float(row.get("top1_prob")),
                        "prob_margin": _to_float(row.get("prob_margin")),
                        "thresholds": mod_thresholds,
                        "explanation": row.get("explanation", ""),
                        "geo_linked": _to_bool(row.get("geo_linked")),
                        "raster_linked": _to_bool(row.get("raster_linked")),
                        "climate_linked": _to_bool(row.get("climate_linked")),
                        "globi_linked": _to_bool(row.get("globi_linked")),
                        "media_relative_path": rel_path,
                        "media_exists": media_exists,
                        "embedding_dim": 384,
                        "model_version": "DINOv2 vit_small_patch14_dinov2.lvd142m",
                    }
                self.observations.append(item)
                self.obs_by_id[obs_id] = item

    def get_overview(self) -> dict[str, Any]:
        modalities = self.report_json.get("modalities", {})
        return {
            "generated_at_utc": self.report_json.get("generated_at_utc", ""),
            "total_evaluated_observations": len(self.observations),
            "modalities": {
                m: {
                    "embedding_dim": d.get("embedding_dim"),
                    "test_triage_counts": d.get("test_triage_counts", {}),
                    "test_false_unfamiliar_rate": d.get("test_false_unfamiliar_rate"),
                    "num_clusters": d.get("hdbscan_test_all", {}).get("num_clusters", 0),
                    "noise_count": d.get("hdbscan_test_all", {}).get("noise_count", 0),
                    "silhouette_score": d.get("hdbscan_test_all", {}).get("silhouette_score"),
                    "ecological_linkage_counts": d.get("ecological_linkage_counts", {}),
                }
                for m, d in modalities.items()
            },
            "species_coverage": {
                "visual_species_count": 22,
                "audio_covered_animal_species": 9,
                "audio_evaluated_sufficient_species": 4,
                "paired_audio_image_observations": 1,
            },
            "limitations": self.report_json.get("limitations", []),
            "scientific_notice": (
                "Potentially unfamiliar biological observations are candidates for expert investigation, "
                "NEVER confirmed new species discoveries."
            ),
        }

    def list_observations(
        self,
        modality: str | None = None,
        triage_state: str | None = None,
        species_id: str | None = None,
        cluster_id: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        filtered = self.observations
        if modality:
            filtered = [o for o in filtered if o["modality"] == modality]
        if triage_state:
            filtered = [o for o in filtered if o["triage_state"] == triage_state]
        if species_id:
            filtered = [
                o
                for o in filtered
                if o["predicted_known_class"] == species_id or o["true_species_id"] == species_id
            ]
        if cluster_id is not None:
            filtered = [o for o in filtered if o["cluster_id"] == cluster_id]

        total = len(filtered)
        page = filtered[offset : offset + limit]
        return {"total": total, "limit": limit, "offset": offset, "items": page}

    def get_ecological_evidence(self, observation_id: str) -> dict[str, Any] | None:
        obs = self.obs_by_id.get(observation_id)
        if obs is None:
            return None
        return self.correlator.correlate(
            species_id=obs.get("predicted_known_class"),
            latitude=obs.get("latitude"),
            longitude=obs.get("longitude"),
            observation_date=obs.get("observation_date"),
            observation_id=obs.get("source_observation_id"),
            modality=obs.get("modality", "visual"),
        )

    def get_observation_detail(self, observation_id: str) -> dict[str, Any] | None:
        obs = self.obs_by_id.get(observation_id)
        if obs is None:
            return None
        detail = dict(obs)
        if obs["modality_type"] == "audio":
            detail["birdnet_segments"] = self.birdnet_segments.get(observation_id, [])
        detail["ecological_evidence"] = self.get_ecological_evidence(observation_id)
        return detail

    def list_clusters(self, modality: str | None = None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m_name, m_data in self.report_json.get("modalities", {}).items():
            if modality and m_name != modality:
                continue
            hdb = m_data.get("hdbscan_test_all", {})
            for cl in hdb.get("clusters", []):
                out.append(
                    {
                        **cl,
                        "modality_key": m_name,
                        "silhouette_score": hdb.get("silhouette_score"),
                        "davies_bouldin_index": hdb.get("davies_bouldin_index"),
                        "noise_count": hdb.get("noise_count"),
                    }
                )
        return out

    def list_paired_multimodal(self) -> list[dict[str, Any]]:
        """Return the 23 verified paired image+audio observations (Stage 1 + Stage 6)."""
        paired_preds: dict[str, Any] = {}
        pp_path = self.pm.datasets_dir / "phase7" / "multimodal_paired_predictions.json"
        if pp_path.exists():
            paired_preds = json.loads(pp_path.read_text(encoding="utf-8"))

        items: list[dict[str, Any]] = []
        # 1. Stage 1 paired obs: iNat 148511144
        for r in _read_csv(self.pm.image_records_csv):
            if r.get("original_observation_id") == "148511144":
                aud_row = next(
                    (a for a in self.audio_meta.values() if a.get("external_inat_obs_id") == "148511144"),
                    {},
                )
                oid = "148511144"
                items.append(
                    {
                        "shared_inat_observation_id": oid,
                        "stage": "Stage 1",
                        "scientific_name": r.get("scientific_name", ""),
                        "common_name": r.get("common_name", ""),
                        "species_id": r.get("species_id", ""),
                        "latitude": _to_float(r.get("latitude")),
                        "longitude": _to_float(r.get("longitude")),
                        "observation_date": r.get("observation_date", ""),
                        "image_relative_path": r.get("relative_image_path", ""),
                        "image_exists": (self.root / r.get("relative_image_path", "")).exists(),
                        "audio_relative_path": aud_row.get("derived_mp3_relative_path") or aud_row.get("relative_audio_path", ""),
                        "audio_exists": bool(aud_row),
                        "image_licence": r.get("licence", ""),
                        "audio_licence": aud_row.get("licence", ""),
                        "attribution": r.get("attribution", ""),
                        "modality_link_basis": "shared_inat_observation_id",
                        "predictions": paired_preds.get(oid, {}),
                        "ecological_evidence": self.correlator.correlate(
                            species_id=r.get("species_id"),
                            latitude=r.get("latitude"),
                            longitude=r.get("longitude"),
                            observation_date=r.get("observation_date"),
                            observation_id=oid,
                            modality="multimodal_paired",
                        ),
                    }
                )
                break

        # 2. Stage 6 paired obs (22)
        for r in _read_csv(self.pm.datasets_dir / "phase6" / "multimodal_observations.csv"):
            if r.get("has_image") == "True" and r.get("has_audio") == "True":
                oid = r.get("source_observation_id", "")
                img_rel = r.get("image_relative_path", "")
                aud_rel = r.get("audio_relative_path", "")
                # Prefer Stage 7 converted MP3 if M4A/AAC
                mp3_cand = self.pm.datasets_dir / "phase7" / "audio_mp3" / r.get("species_id", "") / f"{Path(aud_rel).stem}.mp3"
                play_rel = self.pm.relative_posix(mp3_cand) if mp3_cand.exists() else aud_rel
                items.append(
                    {
                        "shared_inat_observation_id": oid,
                        "stage": "Stage 6",
                        "scientific_name": r.get("scientific_name", ""),
                        "common_name": r.get("common_name", ""),
                        "species_id": r.get("species_id", ""),
                        "latitude": _to_float(r.get("latitude")),
                        "longitude": _to_float(r.get("longitude")),
                        "observation_date": r.get("observation_date", ""),
                        "image_relative_path": img_rel,
                        "image_exists": bool(img_rel and (self.root / img_rel).exists()),
                        "audio_relative_path": play_rel,
                        "audio_exists": bool(play_rel and (self.root / play_rel).exists()),
                        "image_licence": r.get("image_licence", ""),
                        "audio_licence": r.get("audio_licence", ""),
                        "attribution": r.get("attribution", ""),
                        "modality_link_basis": r.get("modality_link_basis", "shared_inat_observation_id"),
                        "predictions": paired_preds.get(oid, {}),
                        "ecological_evidence": self.correlator.correlate(
                            species_id=r.get("species_id"),
                            latitude=r.get("latitude"),
                            longitude=r.get("longitude"),
                            observation_date=r.get("observation_date"),
                            observation_id=oid,
                            modality="multimodal_paired",
                        ),
                    }
                )
        return items
