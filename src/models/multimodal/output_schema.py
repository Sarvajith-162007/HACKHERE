"""Phase 10B — Hardened Common Multimodal Evidence Output Contract.

Preserves full backward compatibility with all Phase 9A–9E field names while adding:
  - model_name, taxon_rank, source_submodality
  - event_id, observation_id, timestamp, latitude, longitude, licence, provenance
  - primary_candidates & fallback_candidates (strictly separated; never mixed!)
  - explanation
  - sanitize_for_json() guaranteeing raw NumPy arrays/embeddings never leak into JSON
  - to_contract_dict() canonical schema view + reliable to_json() serialization
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

MAYBE_RELATED_CAUTION = "MAYBE RELATED TO THIS SPECIES"
_INTERNAL_KEYS = {"embedding", "_embedding", "raw_embedding"}


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert objects to JSON-safe Python primitives, dropping internal embeddings."""
    if isinstance(obj, dict):
        return {
            str(k): sanitize_for_json(v)
            for k, v in obj.items()
            if str(k) not in _INTERNAL_KEYS and not isinstance(v, np.ndarray)
        }
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj if not isinstance(v, np.ndarray)]
    if isinstance(obj, np.ndarray):
        return f"<internal_array shape={tuple(obj.shape)} dtype={obj.dtype}>"
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def normalize_candidate(
    cand: dict[str, Any],
    *,
    source_model: str,
    source_role: str,
    score_kind: str,
) -> dict[str, Any]:
    """Normalize a candidate species record while preserving original score semantics & provenance."""
    raw_score = cand.get("score")
    if raw_score is None:
        raw_score = cand.get("similarity")
    if raw_score is None:
        raw_score = cand.get("probability")
    if raw_score is None:
        raw_score = 0.0
    out: dict[str, Any] = {
        "scientific_name": str(cand.get("scientific_name") or ""),
        "common_name": str(cand.get("common_name") or ""),
        "gbif_taxon_key": str(cand.get("gbif_taxon_key") or ""),
        "taxon_rank": str(cand.get("taxon_rank") or ("species" if " " in str(cand.get("scientific_name") or "").strip() else "")),
        "score": round(float(raw_score), 4),
        "score_kind": str(cand.get("score_kind") or score_kind),
        "source_model": str(cand.get("source_model") or source_model),
        "source_role": str(cand.get("source_role") or source_role),
    }
    if "group" in cand and cand.get("group"):
        out["group"] = str(cand["group"])
    if "embedding_cosine" in cand and cand.get("embedding_cosine") is not None:
        out["embedding_cosine"] = round(float(cand["embedding_cosine"]), 4)
    if "taxonomy" in cand and isinstance(cand.get("taxonomy"), dict):
        out["taxonomy"] = sanitize_for_json(cand["taxonomy"])
    if "is_environment" in cand:
        out["is_environment"] = bool(cand["is_environment"])
    return out


@dataclass
class BiodiversityEvidence:
    # Existing Phase 9A–9E fields (preserved verbatim for backward compatibility!)
    input_modality: str  # "image" | "text" | "audio" | "unknown"
    model_id: str
    model_version: str
    predicted_scientific_name: str
    common_name: str = ""
    gbif_taxon_key: str = ""
    candidates: list[dict[str, Any]] = field(default_factory=list)
    score: float = 0.0
    score_kind: str = "uncalibrated"
    recognition_status: str = "unknown"  # "known" | "uncertain" | "unknown" | "environment_background"
    evidence_source: str = "primary_trained"  # "primary_trained" | "fallback" | "reconciled" | "adapter" | "mock"
    fallback_used: bool = False
    fallback_model_id: str = ""
    caution_message: str = ""
    uncertainty_reason: str = ""
    processing_status: str = "ok"  # "ok" | "error"
    warnings: list[str] = field(default_factory=list)
    raw_primary: dict[str, Any] = field(default_factory=dict)
    raw_fallback: dict[str, Any] = field(default_factory=dict)

    # Phase 10B extended contract fields (strictly optional — never fabricated!)
    model_name: str = ""
    taxon_rank: str = ""
    source_submodality: str = ""  # e.g., "field_photo" | "camera_trap" | ""
    event_id: str = ""
    observation_id: str = ""
    timestamp: str = ""
    latitude: float | None = None
    longitude: float | None = None
    licence: str = ""
    provenance: dict[str, Any] = field(default_factory=dict)
    primary_candidates: list[dict[str, Any]] = field(default_factory=list)
    fallback_candidates: list[dict[str, Any]] = field(default_factory=list)
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Backward-compatible JSON-safe dict (internal NumPy embeddings automatically stripped)."""
        return sanitize_for_json(asdict(self))

    def to_contract_dict(self) -> dict[str, Any]:
        """Canonical Phase 10B shared evidence contract view (strictly JSON-safe)."""
        return sanitize_for_json({
            "modality": self.input_modality,
            "source_submodality": self.source_submodality,
            "model_id": self.model_id,
            "model_name": self.model_name or self.model_id,
            "model_version": self.model_version,
            "scientific_name": self.predicted_scientific_name,
            "common_name": self.common_name,
            "gbif_taxon_key": self.gbif_taxon_key,
            "taxon_rank": self.taxon_rank,
            "candidate_species": self.candidates,
            "primary_candidates": self.primary_candidates,
            "fallback_candidates": self.fallback_candidates,
            "score_type": self.score_kind,
            "score_value": self.score,
            "recognition_status": self.recognition_status,
            "evidence_source": self.evidence_source,
            "provenance": self.provenance,
            "event_id": self.event_id,
            "observation_id": self.observation_id,
            "timestamp": self.timestamp,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "licence": self.licence,
            "fallback_used": self.fallback_used,
            "fallback_model_id": self.fallback_model_id,
            "caution_message": self.caution_message,
            "uncertainty_reason": self.uncertainty_reason,
            "explanation": self.explanation,
            "processing_status": self.processing_status,
            "warnings": self.warnings,
        })

    def to_json(self, *, canonical: bool = False) -> str:
        payload = self.to_contract_dict() if canonical else self.to_dict()
        return json.dumps(payload, ensure_ascii=False)
