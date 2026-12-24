"""Lightweight, evidence-grounded scientific explanation assistant (Phase E).

Generates structured explanations strictly from observed Stage 3 scores,
quality gates, species_profiles.jsonl, taxonomy, and EcologicalCorrelator
records. Never uses multi-agent swarms or fabricates missing evidence.
"""

from __future__ import annotations

from typing import Any


def build_grounded_explanation(
    observation: dict[str, Any],
    ecology: dict[str, Any],
    species_profiles: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build an evidence-cited explanation distinguishing facts from model outputs."""
    obs_id = observation["observation_id"]
    state = observation["triage_state"]
    pred_cls = observation.get("predicted_known_class", "unknown")
    proto_cls = observation.get("nearest_prototype_class", "unknown")

    # 1. Model interpretation & triage rationale
    model_facts = [
        f"Modality: {observation['modality']} ({observation['model_version']}, {observation['embedding_dim']}-dim).",
        f"Triage state: `{state}` (quality: `{observation['quality_status']}`).",
        (
            f"Novelty scores: cosine_sim={observation.get('max_cosine_sim')}, "
            f"mahalanobis={observation.get('min_mahalanobis_dist')}, "
            f"entropy={observation.get('predictive_entropy')}, "
            f"margin={observation.get('prob_margin')}."
        ),
        f"Model interpretation: {observation.get('explanation', '')}",
    ]
    if state == "potentially_unfamiliar_biological":
        model_facts.append(
            "Scientific caveat: Flagged as an unfamiliar candidate for expert review; "
            "this is NOT a confirmed new species discovery."
        )

    # 2. Direct observation metadata
    direct = ecology.get("direct_observation_metadata", {})
    lat = direct.get("latitude")
    lon = direct.get("longitude")
    dt = direct.get("observation_date")
    direct_facts: list[str] = []
    missing_items: list[str] = []
    if lat is not None and lon is not None:
        direct_facts.append(f"Recorded coordinates: ({lat:.5f}, {lon:.5f}) [direct_observation_metadata].")
    else:
        missing_items.append("Geographic coordinates (latitude/longitude) are unavailable for this observation.")
    if dt:
        direct_facts.append(f"Recorded timestamp/date: {dt} [direct_observation_metadata].")
    else:
        missing_items.append("Observation timestamp/date is unavailable.")

    # 3. Observation-level vs Species-level ecological context
    ctx = ecology.get("inferred_ecological_context", {})
    eco_facts: list[str] = []
    citations: list[str] = []

    if "land_cover_worldcover_10m" in ctx:
        lc = ctx["land_cover_worldcover_10m"]
        eco_facts.append(f"Site land cover (observation-level): {lc['class_label']} (code {lc['class_code']}).")
        citations.append(lc["provenance"])
    else:
        missing_items.append("ESA WorldCover 10m land cover unavailable (outside Western Ghats AOI clips or missing coords).")

    if "elevation_copernicus_dem_90m" in ctx:
        el = ctx["elevation_copernicus_dem_90m"]
        eco_facts.append(f"Site elevation (observation-level): {el['elevation_m']} m.")
        citations.append(el["provenance"])

    if "climate_nasa_power" in ctx:
        cl = ctx["climate_nasa_power"]
        eco_facts.append(
            f"Monthly climate (observation-level, {cl['year_month']}): "
            f"T2M={cl['t2m_c']} °C, Precip={cl['precip_mm_day']} mm/day, RH={cl['rh2m_pct']}%."
        )
        citations.append(cl["provenance"])

    if "globi_interactions" in ctx:
        gl = ctx["globi_interactions"]
        eco_facts.append(
            f"Species-level GloBI interactions for `{pred_cls}`: {gl['interaction_count']} records "
            f"(top types: {gl['top_interaction_types']}; NOT a direct observation at this site)."
        )
        citations.append(gl["provenance"])

    profile = species_profiles.get(pred_cls) or species_profiles.get(proto_cls)
    if profile and profile.get("summary"):
        eco_facts.append(
            f"Species-level profile ({profile.get('scientific_name', pred_cls)}): "
            f"{str(profile['summary'])[:240]}..."
        )
        citations.append(f"datasets/text/species_profiles.jsonl ({profile.get('source', 'Wikipedia/Catalogue')})")

    return {
        "observation_id": obs_id,
        "triage_state": state,
        "predicted_known_class": pred_cls,
        "model_interpretation": model_facts,
        "direct_observation_facts": direct_facts,
        "ecological_context_facts": eco_facts,
        "unavailable_evidence": missing_items,
        "citations": sorted(set(citations)),
    }
