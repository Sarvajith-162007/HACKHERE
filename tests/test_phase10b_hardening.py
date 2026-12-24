"""Phase 10B — Targeted Tests for Hardened Schema, Router, Open-Set Handler & Event-Aware Fusion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from src.models.audio.audio_adapter import AudioAdapter, MockAudioBackend
from src.models.multimodal.baseline_connector import BaselineMultimodalConnector
from src.models.multimodal.evidence_fusion import fuse_multimodal_evidence
from src.models.multimodal.modality_router import detect_modality, route_input
from src.models.multimodal.open_set_handler import resolve_open_set
from src.models.multimodal.output_schema import (
    MAYBE_RELATED_CAUTION,
    BiodiversityEvidence,
    sanitize_for_json,
)

ROOT = Path(__file__).resolve().parents[1]


def test_01_schema_serialization_strips_numpy_embeddings() -> None:
    emb = np.ones((1280,), dtype=np.float32) * 0.25
    ev = BiodiversityEvidence(
        input_modality="image",
        model_id="image_v3_1_efficientnet_b0",
        model_name="EfficientNet-B0 Image V3.1",
        model_version="3.1.0",
        predicted_scientific_name="Pavo cristatus",
        gbif_taxon_key="9451184",
        taxon_rank="species",
        score=0.8123,
        score_kind="dual_score",
        recognition_status="known",
        event_id="evt_001",
        observation_id="obs_001",
        timestamp="2026-12-24T10:00:00+05:30",
        latitude=11.4102,
        longitude=76.6950,
        licence="CC-BY-4.0",
        provenance={"source": "gbif", "record_id": "12345"},
        explanation="Confident primary match.",
        raw_primary={"dual_score": np.float32(0.8123), "embedding": emb},
    )
    js_legacy = ev.to_json(canonical=False)
    js_canon = ev.to_json(canonical=True)
    d_leg = json.loads(js_legacy)
    d_can = json.loads(js_canon)
    assert "embedding" not in d_leg["raw_primary"]
    assert isinstance(d_leg["raw_primary"]["dual_score"], float)
    for k in ("modality", "model_id", "model_name", "model_version", "scientific_name", "gbif_taxon_key",
              "taxon_rank", "candidate_species", "score_type", "score_value", "recognition_status",
              "provenance", "event_id", "observation_id", "timestamp", "latitude", "longitude",
              "licence", "fallback_used", "warnings", "explanation"):
        assert k in d_can
    assert d_can["gbif_taxon_key"] == "9451184"
    assert d_can["latitude"] == 11.4102


def test_02_schema_missing_metadata_does_not_fabricate() -> None:
    ev = BiodiversityEvidence(
        input_modality="text", model_id="t", model_version="3.0.0",
        predicted_scientific_name="", recognition_status="unknown",
    )
    c = ev.to_contract_dict()
    assert c["gbif_taxon_key"] == ""
    assert c["event_id"] == ""
    assert c["latitude"] is None
    assert c["longitude"] is None
    assert c["licence"] == ""
    assert c["provenance"] == {}


def test_03_router_valid_and_missing_paths(tmp_path: Path) -> None:
    img_p = tmp_path / "sample.jpg"
    Image.new("RGB", (16, 16), (0, 128, 0)).save(img_p)
    aud_p = tmp_path / "sample.wav"
    aud_p.write_bytes(b"RIFF")
    pdf_p = tmp_path / "report.pdf"
    pdf_p.write_bytes(b"%PDF")

    assert route_input(img_p)["modality"] == "image"
    assert route_input(str(img_p))["modality"] == "image"
    assert route_input(aud_p)["modality"] == "audio"
    assert route_input(str(aud_p))["modality"] == "audio"
    assert route_input("Pavo cristatus")["modality"] == "text"
    assert route_input("green bird near forest stream")["modality"] == "text"
    assert route_input(Image.new("RGB", (8, 8)))["modality"] == "image"

    # Critical Phase 10A bug fix: missing .jpg / .wav string MUST NOT route to "text"!
    miss_jpg = route_input(str(tmp_path / "missing_bird.jpg"))
    assert miss_jpg["ok"] is False
    assert miss_jpg["modality"] == "unknown"
    assert "Missing image file" in miss_jpg["error"]
    assert detect_modality("does_not_exist.wav") == "unknown"

    # Unsupported file types
    bad_pdf = route_input(pdf_p)
    assert bad_pdf["ok"] is False
    assert bad_pdf["modality"] == "unknown"
    assert "Unsupported file type" in bad_pdf["error"]
    assert route_input("archive.zip")["ok"] is False

    # Explicit modality override (including camera_trap!)
    exp_ct = route_input(img_p, explicit_modality="camera_trap")
    assert exp_ct["ok"] is True
    assert exp_ct["modality"] == "image"
    assert exp_ct["submodality"] == "camera_trap"
    assert route_input(img_p, explicit_modality="video")["ok"] is False


def test_04_open_set_fallback_preserves_taxon_id_and_separates_scores() -> None:
    emb = np.zeros((1280,), dtype=np.float32)
    primary = {
        "ok": True, "model_id": "image_v3_1_efficientnet_b0", "model_name": "EfficientNet-B0 Image V3.1",
        "version": "3.1.0", "status": "uncertain", "dual_score": 0.44, "score_kind": "dual_score",
        "embedding": emb,
        "candidates": [{"gbif_taxon_key": "9125207", "scientific_name": "Calotes versicolor", "probability": 0.44}],
    }
    def fb() -> dict[str, Any]:
        return {
            "ok": True, "model_id": "bioclip2_vit_l_14", "status": "uncertain",
            "top_score": 0.7729, "score_kind": "zero_shot_cosine_similarity",
            "candidates": [{"gbif_taxon_key": "2466246", "scientific_name": "Calotes calotes", "common_name": "Green Forest Lizard", "similarity": 0.7729}],
        }
    ev = resolve_open_set("image", primary, fallback_fn=fb, min_candidate_score=0.35, context={"event_id": "e1"})
    assert ev.fallback_used is True
    assert ev.gbif_taxon_key == "2466246"  # Preserved from fallback!
    assert ev.model_name == "EfficientNet-B0 Image V3.1"
    assert ev.recognition_status == "uncertain"
    assert ev.caution_message == MAYBE_RELATED_CAUTION
    assert ev.event_id == "e1"
    # Primary & fallback score families strictly separated!
    assert all(c["source_role"] == "fallback" and c["score_kind"] == "zero_shot_cosine_similarity" for c in ev.candidates)
    assert all(c["source_role"] == "primary" and c["score_kind"] == "dual_score" for c in ev.primary_candidates)
    assert len(ev.fallback_candidates) == 1
    assert "embedding" not in ev.to_dict()["raw_primary"]
    # Guaranteed JSON-serializable!
    json.loads(ev.to_json(canonical=True))


def test_05_open_set_case_c_and_case_d() -> None:
    p_c = {
        "ok": True, "model_id": "img", "version": "3.1.0", "status": "unknown", "dual_score": 0.20,
        "score_kind": "dual_score",
        "candidates": [{"gbif_taxon_key": "9451184", "scientific_name": "Pavo cristatus", "probability": 0.20}],
        "nearest_embedding_candidates": [{"gbif_taxon_key": "9451184", "scientific_name": "Pavo cristatus", "similarity": 0.55}],
    }
    ev_c = resolve_open_set("image", p_c, fallback_fn=lambda: {"ok": False}, min_candidate_score=0.35)
    assert ev_c.recognition_status == "unknown"
    assert ev_c.predicted_scientific_name == ""
    assert ev_c.gbif_taxon_key == ""
    assert ev_c.candidates[0]["gbif_taxon_key"] == "9451184"
    assert ev_c.caution_message == MAYBE_RELATED_CAUTION

    p_d = {
        "ok": True, "model_id": "img", "version": "3.1.0", "status": "unknown", "dual_score": 0.04,
        "score_kind": "dual_score", "candidates": [], "nearest_embedding_candidates": [],
    }
    ev_d = resolve_open_set("image", p_d, fallback_fn=lambda: {"ok": True, "model_id": "bc", "status": "unknown", "top_score": 0.61, "candidates": []}, min_candidate_score=0.35)
    assert ev_d.recognition_status == "unknown"
    assert ev_d.candidates == []
    assert ev_d.caution_message == ""


def test_06_fusion_event_linking_and_unrelated_observations() -> None:
    e_img = BiodiversityEvidence(
        input_modality="image", model_id="img", model_version="3.1.0",
        predicted_scientific_name="Pavo cristatus", gbif_taxon_key="9451184",
        score=0.80, score_kind="dual_score", recognition_status="known",
        event_id="evt_A", timestamp="2026-12-24T08:00:00Z", latitude=11.41, longitude=76.70,
    )
    e_txt_same = BiodiversityEvidence(
        input_modality="text", model_id="txt", model_version="3.0.0",
        predicted_scientific_name="Pavo cristatus", gbif_taxon_key="9451184",
        score=1.0, score_kind="exact_match", recognition_status="known",
        event_id="evt_A",
    )
    f_same = fuse_multimodal_evidence([e_img, e_txt_same])
    assert f_same["event_link_verified"] is True
    assert f_same["event_link_basis"] == "shared_event_id"
    assert f_same["status"] == "known_multimodal_agreement"
    assert f_same["consensus_gbif_taxon_key"] == "9451184"
    assert f_same["taxonomic_agreement_rank"] == "species"

    # Conflicting event IDs -> NEVER merged!
    e_txt_diff = BiodiversityEvidence(
        input_modality="text", model_id="txt", model_version="3.0.0",
        predicted_scientific_name="Pavo cristatus", gbif_taxon_key="9451184",
        score=1.0, score_kind="exact_match", recognition_status="known",
        event_id="evt_B",
    )
    f_diff = fuse_multimodal_evidence([e_img, e_txt_diff])
    assert f_diff["event_link_verified"] is False
    assert f_diff["event_link_basis"] == "conflicting_events"
    assert f_diff["consensus_species"] == ""
    assert f_diff["status"] == "consistent_species_unverified_event"

    # Spatiotemporal match (2 min, ~0.01 km) -> linked!
    e_aud_near = BiodiversityEvidence(
        input_modality="audio", model_id="aud", model_version="1.0",
        predicted_scientific_name="Pavo cristatus", gbif_taxon_key="9451184",
        score=0.90, score_kind="softmax_probability", recognition_status="known",
        timestamp="2026-12-24T08:02:00Z", latitude=11.41005, longitude=76.70005,
    )
    f_near = fuse_multimodal_evidence([e_img, e_aud_near])
    assert f_near["event_link_verified"] is True
    assert f_near["event_link_basis"] == "spatiotemporal_match"

    # Distant observation (5 hours apart) -> NOT merged!
    e_aud_far = BiodiversityEvidence(
        input_modality="audio", model_id="aud", model_version="1.0",
        predicted_scientific_name="Pavo cristatus", gbif_taxon_key="9451184",
        score=0.90, score_kind="softmax_probability", recognition_status="known",
        timestamp="2026-12-24T13:00:00Z", latitude=11.60, longitude=76.90,
    )
    f_far = fuse_multimodal_evidence([e_img, e_aud_far])
    assert f_far["event_link_verified"] is False
    assert f_far["event_link_basis"] == "conflicting_events"
    assert f_far["consensus_species"] == ""


def test_07_fusion_genus_vs_species_disagreement_and_partial_failure() -> None:
    e1 = BiodiversityEvidence(
        input_modality="image", model_id="img", model_version="3.1.0",
        predicted_scientific_name="Calotes versicolor", gbif_taxon_key="9125207",
        score=0.75, score_kind="dual_score", recognition_status="known",
    )
    e2 = BiodiversityEvidence(
        input_modality="text", model_id="txt", model_version="3.0.0",
        predicted_scientific_name="Calotes calotes", gbif_taxon_key="2466246",
        score=1.0, score_kind="exact_match", recognition_status="known",
    )
    fg = fuse_multimodal_evidence([e1, e2])
    assert fg["disagreement_detected"] is True
    assert fg["taxonomic_agreement_rank"] == "genus"
    assert fg["shared_genus"] == "calotes"
    assert fg["status"] == "disagreement_review_required"
    assert fg["caution_message"] == MAYBE_RELATED_CAUTION
    # Separate scores preserved, never averaged!
    assert len(fg["modality_scores"]) == 2
    assert fg["modality_scores"][0]["score_type"] == "dual_score"
    assert fg["modality_scores"][1]["score_type"] == "exact_match"

    # Partial modality error does NOT crash valid modality
    e_err = BiodiversityEvidence(
        input_modality="audio", model_id="aud", model_version="0",
        predicted_scientific_name="", recognition_status="unknown", processing_status="error",
    )
    fp = fuse_multimodal_evidence([e1, e_err])
    assert fp["partial_modality_failure"] is True
    assert fp["failed_modalities"] == ["audio"]


def test_08_fusion_empty_input_and_connector_missing_auto_path() -> None:
    f0 = fuse_multimodal_evidence([])
    assert f0["status"] == "no_input"
    assert f0["modality_scores"] == []

    mock_audio = MockAudioBackend(label="Pavo cristatus", score=0.8, status="known")
    conn = BaselineMultimodalConnector(audio_adapter=AudioAdapter(backend=mock_audio))
    res = conn.analyze(auto_item="nonexistent_photo.jpg")
    assert res["partial_modality_failure"] is False
    assert res["failed_modalities"] == ["unknown"]
    assert res["modality_evidence"][0]["processing_status"] == "error"
    assert "Missing image file" in res["modality_evidence"][0]["uncertainty_reason"]
    # Entire analyze() response is strictly JSON-serializable!
    json.loads(json.dumps(res))
