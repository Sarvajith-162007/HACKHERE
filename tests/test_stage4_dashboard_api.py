"""Offline unit and API tests for Stage 4 Investigation Dashboard & Backend."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.backend.api import app, get_service
from app.backend.explanation_assistant import build_grounded_explanation


def test_api_health_and_overview() -> None:
    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.json()["observations_loaded"] > 0

    r_ov = client.get("/overview")
    assert r_ov.status_code == 200
    data = r_ov.json()
    assert "visual_animals" in data["modalities"]
    assert "audio_birdnet_v3" in data["modalities"]
    assert "never confirmed new species" in data["scientific_notice"].lower()


def test_api_observations_filter_and_404() -> None:
    client = TestClient(app)
    r_list = client.get("/observations?modality=audio_birdnet_v3&limit=5")
    assert r_list.status_code == 200
    items = r_list.json()["items"]
    assert len(items) > 0
    assert all(i["modality_type"] == "audio" for i in items)

    r_404 = client.get("/observations/nonexistent_obs_xyz_999")
    assert r_404.status_code == 404

    r_eco_404 = client.get("/observations/nonexistent_obs_xyz_999/ecology")
    assert r_eco_404.status_code == 404


def test_api_ecological_provenance_and_explanation() -> None:
    client = TestClient(app)
    svc = get_service()
    # Pick first visual observation with GloBI linkage
    vis_obs = next(o for o in svc.observations if o["modality_type"] == "visual" and o["globi_linked"])
    obs_id = vis_obs["observation_id"]

    r_eco = client.get(f"/observations/{obs_id}/ecology")
    assert r_eco.status_code == 200
    ctx = r_eco.json()["inferred_ecological_context"]
    assert ctx["globi_interactions"]["evidence_scope"] == "species_level"
    assert "NOT a direct observation" in ctx["globi_interactions"]["scope_note"]

    r_exp = client.get(f"/observations/{obs_id}/explain")
    assert r_exp.status_code == 200
    exp = r_exp.json()
    assert exp["observation_id"] == obs_id
    assert len(exp["citations"]) > 0


def test_missing_media_and_missing_ecology_handled_gracefully() -> None:
    obs_stub = {
        "observation_id": "missing_obs_1",
        "modality": "audio_birdnet_v3",
        "model_version": "BirdNET v3.0",
        "embedding_dim": 1280,
        "triage_state": "potentially_unfamiliar_biological",
        "quality_status": "acceptable",
        "predicted_known_class": "unknown_sp",
        "nearest_prototype_class": "pavo_cristatus",
        "max_cosine_sim": 0.21,
        "min_mahalanobis_dist": 60.0,
        "predictive_entropy": 0.9,
        "prob_margin": 0.05,
        "explanation": "Flagged for review.",
    }
    eco_stub = {
        "direct_observation_metadata": {"latitude": None, "longitude": None, "observation_date": None},
        "inferred_ecological_context": {},
    }
    exp = build_grounded_explanation(obs_stub, eco_stub, {})
    assert any("unavailable" in m.lower() for m in exp["unavailable_evidence"])
    assert any("NOT a confirmed new species" in m for m in exp["model_interpretation"])
