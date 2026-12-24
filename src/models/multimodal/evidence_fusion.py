"""Phase 10B — Hardened Event-Aware Multimodal Evidence Fusion.

Guarantees:
  - Preferred taxonomic identity is `gbif_taxon_key`; controlled scientific-name fallback ONLY when missing.
  - Distinguishes species-level, genus-level, and family-level agreement vs true conflict.
  - Never automatically merges unrelated observations (requires verified event link:
    explicit flag, shared non-empty `event_id`, or tight spatiotemporal match <=10 min & <=0.1 km).
  - Never averages or blends incompatible confidence/similarity scores.
  - Explicitly reports disagreement, partial modality failures, and separate per-modality scores.
  - Entire output payload is guaranteed JSON-serializable via sanitize_for_json().
"""

from __future__ import annotations

import csv
import math
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.models.multimodal.output_schema import (
    MAYBE_RELATED_CAUTION,
    BiodiversityEvidence,
    sanitize_for_json,
)

ROOT = Path(__file__).resolve().parents[3]
TAXONOMY_CSV = ROOT / "datasets" / "text" / "taxonomy.csv"


@lru_cache(maxsize=1)
def _load_taxonomy_ranks() -> dict[str, dict[str, str]]:
    """Read-only lookup mapping lowercase scientific name -> {genus, family, order, class, kingdom}."""
    table: dict[str, dict[str, str]] = {}
    if not TAXONOMY_CSV.exists():
        return table
    try:
        with TAXONOMY_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                sci = (r.get("scientific_name_shortlist") or "").strip().lower()
                if not sci:
                    continue
                table[sci] = {
                    "genus": (r.get("genus") or "").strip().lower(),
                    "family": (r.get("family") or "").strip().lower(),
                    "order": (r.get("order") or "").strip().lower(),
                    "class": (r.get("class_name") or "").strip().lower(),
                    "kingdom": (r.get("kingdom") or "").strip().lower(),
                }
    except Exception:
        return table
    return table


def _parse_iso(ts: str) -> datetime | None:
    s = (ts or "").strip()
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def _assess_event_link(
    evidences: list[BiodiversityEvidence],
    same_event_verified: bool,
) -> tuple[bool, str, list[str]]:
    if len(evidences) <= 1:
        return True, "single_observation", []

    if same_event_verified:
        return True, "explicit_flag", []

    event_ids = [e.event_id.strip() for e in evidences if e.event_id.strip()]
    if event_ids:
        unique_ids = set(event_ids)
        if len(unique_ids) > 1:
            return False, "conflicting_events", [
                f"Conflicting event IDs detected ({sorted(unique_ids)}); observations MUST NOT be merged."
            ]
        if len(event_ids) == len(evidences):
            return True, "shared_event_id", []

    # Check pairwise spatiotemporal closeness ONLY if every evidence has both timestamp and GPS
    parsed_ts = [_parse_iso(e.timestamp) for e in evidences]
    coords = [(e.latitude, e.longitude) for e in evidences]
    if all(t is not None for t in parsed_ts) and all(la is not None and lo is not None for la, lo in coords):
        max_dt_min = 0.0
        max_dist_km = 0.0
        for i in range(len(evidences)):
            for j in range(i + 1, len(evidences)):
                dt = abs((parsed_ts[i] - parsed_ts[j]).total_seconds()) / 60.0  # type: ignore[operator]
                dist = _haversine_km(coords[i][0], coords[i][1], coords[j][0], coords[j][1])  # type: ignore[arg-type]
                max_dt_min = max(max_dt_min, dt)
                max_dist_km = max(max_dist_km, dist)
        if max_dt_min <= 10.0 and max_dist_km <= 0.1:
            return True, "spatiotemporal_match", []
        if max_dt_min > 60.0 or max_dist_km > 1.0:
            return False, "conflicting_events", [
                f"Observations are separated in space/time (Δt={max_dt_min:.1f} min, Δd={max_dist_km:.2f} km); not merged."
            ]

    return False, "unverified", [
        "Multiple modalities were NOT verified as the same physical event; evidence is shown side-by-side without forced event merging."
    ]


def _canonical_taxon_id(e: BiodiversityEvidence) -> tuple[str, str]:
    """Return (identity_key, identity_basis) preferring gbif_taxon_key over scientific_name."""
    gk = (e.gbif_taxon_key or "").strip()
    if gk:
        return f"gbif:{gk}", "gbif_taxon_key"
    sci = " ".join((e.predicted_scientific_name or "").strip().lower().split())
    return f"name:{sci}", "scientific_name_fallback"


def _genus_family_for(e: BiodiversityEvidence, tax_table: dict[str, dict[str, str]]) -> tuple[str, str]:
    sci = " ".join((e.predicted_scientific_name or "").strip().lower().split())
    t = tax_table.get(sci)
    if t:
        return t.get("genus", ""), t.get("family", "")
    # Controlled genus fallback from binomial string only
    parts = sci.split()
    genus = parts[0] if len(parts) >= 2 else ""
    return genus, ""


def fuse_multimodal_evidence(
    evidences: list[BiodiversityEvidence],
    same_event_verified: bool = False,
) -> dict[str, Any]:
    if not evidences:
        return {
            "status": "no_input",
            "modalities_received": [],
            "failed_modalities": [],
            "partial_modality_failure": False,
            "same_event_verified": same_event_verified,
            "event_link_verified": False,
            "event_link_basis": "no_input",
            "consensus_species": "",
            "consensus_gbif_taxon_key": "",
            "taxonomic_agreement_rank": "none",
            "shared_genus": "",
            "shared_family": "",
            "unique_species_claimed": [],
            "disagreement_detected": False,
            "modality_scores": [],
            "caution_message": "",
            "summary": "No modality inputs provided.",
            "modality_evidence": [],
            "warnings": ["No evidence supplied."],
        }

    modalities = [e.input_modality for e in evidences]
    failed_modalities = [e.input_modality for e in evidences if e.processing_status != "ok"]
    partial_failure = bool(failed_modalities) and len(failed_modalities) < len(evidences)

    link_verified, link_basis, link_warnings = _assess_event_link(evidences, same_event_verified)
    warnings: list[str] = list(link_warnings)
    if failed_modalities:
        warnings.append(f"Modality processing error(s) in: {failed_modalities}. Remaining modalities evaluated independently.")

    # Separate per-modality scores (NEVER averaged!)
    modality_scores = [
        {
            "modality": e.input_modality,
            "model_id": e.model_id,
            "model_version": e.model_version,
            "scientific_name": e.predicted_scientific_name,
            "gbif_taxon_key": e.gbif_taxon_key,
            "score_type": e.score_kind,
            "score_value": e.score,
            "recognition_status": e.recognition_status,
            "fallback_used": e.fallback_used,
        }
        for e in evidences
    ]

    # Active biological claims (excluding errors, blanks, and environmental background!)
    bio_evidences = [
        e for e in evidences
        if e.processing_status == "ok"
        and e.predicted_scientific_name
        and e.recognition_status not in ("environment_background",)
    ]

    # Resolve identities preferring gbif_taxon_key, falling back to normalized scientific_name only if absent
    tax_table = _load_taxonomy_ranks()
    id_keys: list[str] = []
    id_bases: set[str] = set()
    genera: set[str] = set()
    families: set[str] = set()
    for e in bio_evidences:
        ik, ib = _canonical_taxon_id(e)
        id_keys.append(ik)
        id_bases.add(ib)
        g, f = _genus_family_for(e, tax_table)
        if g:
            genera.add(g)
        if f:
            families.add(f)

    # Check if two claims carry the same scientific name but one lacked gbif_taxon_key
    norm_names = sorted({" ".join(e.predicted_scientific_name.strip().split()) for e in bio_evidences})
    norm_names_lower = {s.lower() for s in norm_names}
    unique_ids = sorted(set(id_keys))
    if len(unique_ids) > 1 and len(norm_names_lower) == 1:
        # One claim had gbif_taxon_key and the other lacked it — same binomial!
        unique_ids = [next((k for k in id_keys if k.startswith("gbif:")), id_keys[0])]
        warnings.append("Species identity reconciled via controlled scientific-name fallback because one modality lacked gbif_taxon_key.")

    disagreement = len(unique_ids) > 1
    tax_rank = "none"
    shared_genus = ""
    shared_family = ""
    if len(bio_evidences) >= 1 and len(unique_ids) == 1:
        tax_rank = "species"
    elif disagreement:
        if len(genera) == 1 and len(bio_evidences) >= 2 and all(_genus_family_for(e, tax_table)[0] for e in bio_evidences):
            tax_rank = "genus"
            shared_genus = next(iter(genera))
            warnings.append(f"Species-level disagreement within shared genus '{shared_genus}': {norm_names}. Scores are NOT averaged.")
        elif len(families) == 1 and len(bio_evidences) >= 2 and all(_genus_family_for(e, tax_table)[1] for e in bio_evidences):
            tax_rank = "family"
            shared_family = next(iter(families))
            warnings.append(f"Species/genus disagreement within shared family '{shared_family}': {norm_names}. Scores are NOT averaged.")
        else:
            tax_rank = "none"
            warnings.append(f"DISAGREEMENT DETECTED across modalities: {norm_names}. Scores are NOT averaged.")

    caution = ""
    consensus = ""
    consensus_gk = ""
    if len(evidences) == 1:
        ev = evidences[0]
        if ev.recognition_status == "known":
            consensus = ev.predicted_scientific_name
            consensus_gk = ev.gbif_taxon_key
        caution = ev.caution_message
        overall_status = ev.recognition_status
    elif disagreement:
        overall_status = "disagreement_review_required"
        caution = MAYBE_RELATED_CAUTION
    elif len(unique_ids) == 1:
        rep_ev = next((e for e in bio_evidences if e.gbif_taxon_key), bio_evidences[0])
        known_hits = [e for e in bio_evidences if e.recognition_status == "known"]
        if known_hits and link_verified:
            consensus = rep_ev.predicted_scientific_name
            consensus_gk = rep_ev.gbif_taxon_key
            overall_status = "known_multimodal_agreement"
        elif known_hits and not link_verified:
            # Do NOT claim merged single-event consensus when observations are unverified/conflicting!
            consensus = ""
            consensus_gk = ""
            overall_status = "consistent_species_unverified_event"
            caution = ""
        else:
            overall_status = "uncertain"
            caution = MAYBE_RELATED_CAUTION
    else:
        if any(e.recognition_status == "environment_background" for e in evidences):
            overall_status = "environment_background_or_unknown"
        else:
            overall_status = "unknown"
        if any(e.caution_message for e in evidences):
            caution = MAYBE_RELATED_CAUTION

    return sanitize_for_json({
        "status": overall_status,
        "modalities_received": modalities,
        "failed_modalities": failed_modalities,
        "partial_modality_failure": partial_failure,
        "same_event_verified": same_event_verified,
        "event_link_verified": link_verified,
        "event_link_basis": link_basis,
        "consensus_species": consensus,
        "consensus_gbif_taxon_key": consensus_gk,
        "identity_bases_used": sorted(id_bases),
        "taxonomic_agreement_rank": tax_rank,
        "shared_genus": shared_genus,
        "shared_family": shared_family,
        "unique_species_claimed": norm_names,
        "disagreement_detected": disagreement,
        "modality_scores": modality_scores,
        "caution_message": caution,
        "summary": (
            f"Modalities={modalities} | status={overall_status} | "
            f"link={link_basis} | rank={tax_rank} | "
            f"species_claims={[(e.input_modality, e.predicted_scientific_name, e.recognition_status) for e in bio_evidences]}"
        ),
        "modality_evidence": [e.to_dict() for e in evidences],
        "warnings": warnings,
    })
