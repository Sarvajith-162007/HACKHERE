"""Phase 9A — Comprehensive 12-Scenario Hybrid Multimodal Integration Tests.

Tests routing, fallback invocation, exact "MAYBE RELATED TO THIS SPECIES" caution,
disagreement preservation, failure handling, and common output schema without using
Ghost Population files or modifying protected datasets/checkpoints.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.models.audio.audio_adapter import AudioAdapter, MockAudioBackend
from src.models.multimodal.baseline_connector import BaselineMultimodalConnector
from src.models.multimodal.evidence_fusion import fuse_multimodal_evidence
from src.models.multimodal.modality_router import detect_modality
from src.models.multimodal.open_set_handler import resolve_open_set
from src.models.multimodal.output_schema import MAYBE_RELATED_CAUTION, BiodiversityEvidence

from src.models.image.image_v3_inference import DEFAULT_V3_CKPT

ROOT = Path(__file__).resolve().parents[1]
V3_MAN = ROOT / "datasets" / "dataset_v3" / "metadata" / "expanded" / "manifest_v3_expanded.csv"
IMG_CKPT = DEFAULT_V3_CKPT
TXT_PKL = ROOT / "models" / "text" / "v3" / "text_v3_model.pkl"


@pytest.fixture(scope="module")
def connector() -> BaselineMultimodalConnector:
    return BaselineMultimodalConnector()


@pytest.fixture(scope="module")
def v3_df() -> pd.DataFrame:
    return pd.read_csv(V3_MAN, dtype=str, keep_default_na=False)


def _first_open_cc_path(df: pd.DataFrame, group: str, split: str, mod: str = "image") -> Path | None:
    sub = df[
        (df["modality"] == mod)
        & (df["group"] == group)
        & (df["split"] == split)
        & (~df["licence"].str.lower().str.contains("nc|cdla", na=False))
    ]
    for p in sub["path"]:
        fp = ROOT / p
        if fp.exists():
            return fp
    return None


@pytest.mark.skipif(not (IMG_CKPT.exists() and TXT_PKL.exists()), reason="V3 models not yet trained")
def test_01_known_animal_image_routing(connector: BaselineMultimodalConnector, v3_df: pd.DataFrame) -> None:
    p = _first_open_cc_path(v3_df, "birds", "test")
    assert p is not None
    res = connector.analyze(auto_item=p)
    assert res["modalities_received"] == ["image"]
    ev = res["modality_evidence"][0]
    assert ev["input_modality"] == "image"
    assert ev["processing_status"] == "ok"
    assert ev["model_id"] == "bioclip2_logreg_v3_2"
    assert isinstance(ev["candidates"], list) and len(ev["candidates"]) > 0


@pytest.mark.skipif(not (IMG_CKPT.exists() and TXT_PKL.exists()), reason="V3 models not yet trained")
def test_02_known_plant_image_routing(connector: BaselineMultimodalConnector, v3_df: pd.DataFrame) -> None:
    p = _first_open_cc_path(v3_df, "plants_fungi", "test")
    assert p is not None
    res = connector.analyze(image=p)
    ev = res["modality_evidence"][0]
    assert ev["input_modality"] == "image"
    assert ev["processing_status"] == "ok"


@pytest.mark.skipif(not (IMG_CKPT.exists() and TXT_PKL.exists()), reason="V3 models not yet trained")
def test_03_unfamiliar_holdout_image(connector: BaselineMultimodalConnector, v3_df: pd.DataFrame) -> None:
    p = _first_open_cc_path(v3_df, "birds", "unknown_holdout") or _first_open_cc_path(v3_df, "reptiles", "unknown_holdout")
    assert p is not None
    res = connector.analyze(image=p)
    ev = res["modality_evidence"][0]
    assert ev["processing_status"] == "ok"
    assert ev["recognition_status"] in ("known", "uncertain", "unknown")
    if ev["recognition_status"] != "known" and ev["candidates"]:
        assert ev["caution_message"] == MAYBE_RELATED_CAUTION


@pytest.mark.skipif(not TXT_PKL.exists(), reason="Text V3 model not yet trained")
def test_04_scientific_name_text(connector: BaselineMultimodalConnector) -> None:
    res = connector.analyze(auto_item="Pavo cristatus")
    assert res["modalities_received"] == ["text"]
    ev = res["modality_evidence"][0]
    assert ev["recognition_status"] == "known"
    assert ev["predicted_scientific_name"] == "Pavo cristatus"
    assert ev["score"] == 1.0


@pytest.mark.skipif(not TXT_PKL.exists(), reason="Text V3 model not yet trained")
def test_05_species_description_text(connector: BaselineMultimodalConnector) -> None:
    res = connector.analyze(text="large brightly coloured pheasant native to India with an iridescent blue neck and long eye-spotted train feathers")
    ev = res["modality_evidence"][0]
    assert ev["input_modality"] == "text"
    assert ev["processing_status"] == "ok"
    assert len(ev["candidates"]) > 0


@pytest.mark.skipif(not TXT_PKL.exists(), reason="Text V3 model not yet trained")
def test_06_unsupported_ambiguous_text(connector: BaselineMultimodalConnector) -> None:
    res = connector.analyze(text="zxqvbnm unknown weird creature from another galaxy")
    ev = res["modality_evidence"][0]
    assert ev["recognition_status"] == "unknown"
    assert ev["predicted_scientific_name"] == ""


def test_07_audio_input_via_mock_adapter_explicitly_labeled() -> None:
    mock_backend = MockAudioBackend(label="Pavo cristatus", score=0.91, status="known")
    conn = BaselineMultimodalConnector(audio_adapter=AudioAdapter(backend=mock_backend))
    res = conn.analyze(audio=Path("dummy_test.wav"))
    ev = res["modality_evidence"][0]
    assert ev["input_modality"] == "audio"
    assert ev["evidence_source"] == "mock"
    assert any("MOCK_AUDIO_BACKEND" in w for w in ev["warnings"])


def test_08_low_confidence_triggers_fallback_with_exact_caution() -> None:
    primary = {
        "ok": True, "model_id": "primary_test", "version": "1.0",
        "status": "uncertain", "top_score": 0.42, "score_kind": "probability",
        "candidates": [{"scientific_name": "Axis axis", "common_name": "Chital", "probability": 0.42}],
    }
    def fb() -> dict[str, Any]:
        return {
            "ok": True, "model_id": "fallback_test", "status": "uncertain",
            "top_score": 0.72, "score_kind": "fallback_similarity",
            "candidates": [{"scientific_name": "Rusa unicolor", "common_name": "Sambar", "similarity": 0.72}],
        }
    ev = resolve_open_set("image", primary, fallback_fn=fb, min_candidate_score=0.25)
    assert ev.fallback_used is True
    assert ev.fallback_model_id == "fallback_test"
    assert ev.recognition_status == "uncertain"
    assert ev.caution_message == "MAYBE RELATED TO THIS SPECIES"


def test_09_fallback_unavailable_case_c_preserves_closest_candidate_without_confirming() -> None:
    primary = {
        "ok": True, "model_id": "primary_test", "version": "1.0",
        "status": "unknown", "top_score": 0.21, "score_kind": "dual_score",
        "candidates": [{"scientific_name": "Calotes versicolor", "probability": 0.21}],
        "nearest_embedding_candidates": [{"scientific_name": "Calotes versicolor", "similarity": 0.58}],
    }
    ev = resolve_open_set("image", primary, fallback_fn=lambda: {"ok": False}, min_candidate_score=0.35)
    assert ev.recognition_status == "unknown"
    assert ev.predicted_scientific_name == ""  # NEVER converted into confirmed known!
    assert ev.caution_message == "MAYBE RELATED TO THIS SPECIES"
    assert ev.candidates[0]["scientific_name"] == "Calotes versicolor"


def test_10_model_disagreement_never_averages_scores() -> None:
    e_img = BiodiversityEvidence(input_modality="image", model_id="img", model_version="3", predicted_scientific_name="Pavo cristatus", score=0.90, recognition_status="known")
    e_txt = BiodiversityEvidence(input_modality="text", model_id="txt", model_version="3", predicted_scientific_name="Axis axis", score=1.00, recognition_status="known")
    fused = fuse_multimodal_evidence([e_img, e_txt], same_event_verified=False)
    assert fused["disagreement_detected"] is True
    assert fused["status"] == "disagreement_review_required"
    assert fused["consensus_species"] == ""
    assert fused["caution_message"] == MAYBE_RELATED_CAUTION


def test_11_unknown_without_reliable_candidate_case_d() -> None:
    primary = {
        "ok": True, "model_id": "primary_test", "version": "1.0",
        "status": "unknown", "top_score": 0.05, "score_kind": "cosine_similarity",
        "candidates": [], "nearest_embedding_candidates": [{"scientific_name": "Axis axis", "similarity": 0.09}],
    }
    ev = resolve_open_set("text", primary, fallback_fn=lambda: {"ok": True, "model_id": "fb", "status": "unknown", "top_score": 0.04, "candidates": []}, min_candidate_score=0.20)
    assert ev.recognition_status == "unknown"
    assert ev.predicted_scientific_name == ""
    assert ev.candidates == []


@pytest.mark.skipif(not (IMG_CKPT.exists() and TXT_PKL.exists()), reason="V3 models not yet trained")
def test_12_all_three_modalities_together(v3_df: pd.DataFrame) -> None:
    img_p = _first_open_cc_path(v3_df, "birds", "test")
    assert img_p is not None
    mock_audio = MockAudioBackend(label="Pavo cristatus", score=0.87, status="known")
    conn = BaselineMultimodalConnector(audio_adapter=AudioAdapter(backend=mock_audio))
    res = conn.analyze(image=img_p, text="Pavo cristatus", audio=Path("mock_peafowl.wav"), same_event_verified=False)
    assert set(res["modalities_received"]) == {"image", "text", "audio"}
    assert len(res["modality_evidence"]) == 3
    assert any("NOT verified as the same physical event" in w for w in res["warnings"])
    assert detect_modality(Image.new("RGB", (64, 64))) == "image"
    assert detect_modality("Panthera pardus") == "text"
