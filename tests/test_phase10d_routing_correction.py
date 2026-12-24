"""Phase 10D — Baseline Routing & Fallback Correction Tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch
from PIL import Image

from src.models.audio.audio_adapter import AudioAdapter, MockAudioBackend
from src.models.image.bioclip2_logreg_inference import BioCLIP2LogRegPredictor
from src.models.image.image_v3_inference import ImageV3Predictor
from src.models.multimodal.baseline_connector import BaselineMultimodalConnector, ImageV31FallbackAdapter
from src.models.multimodal.open_set_handler import resolve_open_set
from src.models.multimodal.output_schema import MAYBE_RELATED_CAUTION

ROOT = Path(__file__).resolve().parents[1]
V3_MAN = ROOT / "datasets" / "dataset_v3" / "metadata" / "expanded" / "manifest_v3_expanded.csv"


@pytest.fixture(scope="module")
def v3_df() -> pd.DataFrame:
    return pd.read_csv(V3_MAN, dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def default_conn() -> BaselineMultimodalConnector:
    return BaselineMultimodalConnector()


def _pick_image(df: pd.DataFrame, split: str, *, sci: str | None = None, mod: str = "image", taxon_in: set[str] | None = None) -> Path:
    sub = df[(df["modality"] == mod) & (df["split"] == split) & (~df["licence"].str.lower().str.contains("nc|cdla", na=False))]
    if sci:
        sub = sub[sub["scientific_name"] == sci]
    if taxon_in is not None:
        sub = sub[sub["gbif_taxon_key"].isin(taxon_in)]
    for _, r in sub.iterrows():
        fp = ROOT / r["path"]
        if fp.exists():
            return fp
    raise FileNotFoundError(f"No image for split={split} sci={sci} mod={mod}")


def test_01_connector_selects_bioclip2_logreg_primary_and_v31_fallback(default_conn: BaselineMultimodalConnector) -> None:
    assert isinstance(default_conn.image_predictor, BioCLIP2LogRegPredictor)
    assert isinstance(default_conn.vision_fallback, ImageV31FallbackAdapter)
    assert default_conn.image_predictor.available is True
    assert default_conn.image_predictor.bundle["C"] == 100.0
    assert default_conn.image_predictor.bundle["ood_method"] == "msp"
    assert round(float(default_conn.image_predictor.bundle["ood_threshold"]), 6) == 0.931928
    assert len(default_conn.image_predictor.bundle["class_keys"]) == 52
    assert default_conn.vision_fallback.v31.ckpt["version"] == "3.1.0"


def test_02_known_image_routing_and_source_roles(default_conn: BaselineMultimodalConnector, v3_df: pd.DataFrame) -> None:
    p = _pick_image(v3_df, "test", sci="Hibiscus rosa-sinensis")
    res = default_conn.analyze(auto_item=p)
    ev = res["modality_evidence"][0]
    assert ev["processing_status"] == "ok"
    assert ev["model_id"] == "bioclip2_logreg_v3_2"
    assert ev["recognition_status"] == "known"
    assert ev["score_kind"] == "softmax_probability"
    assert ev["fallback_used"] is False
    assert all(c["source_role"] == "primary" and c["source_model"] == "bioclip2_logreg_v3_2" for c in ev["primary_candidates"])
    json.dumps(res)


def test_03_unknown_prediction_remains_unknown_and_no_score_blending(default_conn: BaselineMultimodalConnector) -> None:
    blank = Image.new("RGB", (224, 224), (128, 128, 128))
    res = default_conn.analyze(image=blank)
    ev = res["modality_evidence"][0]
    assert ev["processing_status"] == "ok"
    assert ev["recognition_status"] != "known"
    assert "PRIMARY_MODEL_UNAVAILABLE_FALLBACK_USED" not in ev["warnings"]
    assert ev["raw_primary"]["unknown_outcome"] == "unknown / needs expert review"
    json.dumps(res)


def test_04_primary_missing_fallback_available_connector_and_predictor(v3_df: pd.DataFrame) -> None:
    p = _pick_image(v3_df, "test", sci="Hibiscus rosa-sinensis")
    # 1. Direct BioCLIP2LogRegPredictor with missing bundle -> falls back to V3.1
    pred_missing = BioCLIP2LogRegPredictor(bundle_path=ROOT / "models" / "image" / "v3_2_bioclip_lr" / "nonexistent.joblib")
    assert pred_missing.available is False
    out_direct = pred_missing.predict(Image.open(p), top_k=3)
    assert out_direct["ok"] is True
    assert out_direct["primary_unavailable"] is True
    assert out_direct["recognition_status"] == "uncertain"
    assert out_direct["fallback_used"] is True
    assert out_direct["score_kind"] == "dual_score"
    assert "PRIMARY_MODEL_UNAVAILABLE_FALLBACK_USED" in out_direct["warnings"]

    # 2. Via BaselineMultimodalConnector -> resolve_open_set uses ImageV31FallbackAdapter
    conn_fb = BaselineMultimodalConnector(
        image_predictor=pred_missing,
        vision_fallback=ImageV31FallbackAdapter(v31_predictor=pred_missing.v31_fallback),
    )
    res = conn_fb.analyze(image=p)
    ev = res["modality_evidence"][0]
    assert ev["processing_status"] == "ok"
    assert ev["recognition_status"] == "uncertain"
    assert ev["fallback_used"] is True
    assert ev["fallback_model_id"] == "image_v3_1_efficientnet_b0"
    assert ev["score_kind"] == "dual_score"
    assert ev["caution_message"] == MAYBE_RELATED_CAUTION
    assert "PRIMARY_MODEL_UNAVAILABLE_FALLBACK_USED" in ev["warnings"]
    assert all(c["source_role"] == "fallback" and c["source_model"] == "image_v3_1_efficientnet_b0" for c in ev["fallback_candidates"])
    json.dumps(res)


def test_05_primary_missing_and_fallback_unavailable_returns_error() -> None:
    pred_both_missing = BioCLIP2LogRegPredictor(
        bundle_path=ROOT / "models" / "image" / "v3_2_bioclip_lr" / "missing.joblib",
        v31_ckpt=ROOT / "models" / "image" / "v3_1" / "missing_v31.pt",
    )
    assert pred_both_missing.available is False
    assert pred_both_missing.v31_fallback.available is False
    out = pred_both_missing.predict(Image.new("RGB", (64, 64)))
    assert out["ok"] is False

    conn_both = BaselineMultimodalConnector(
        image_predictor=pred_both_missing,
        vision_fallback=ImageV31FallbackAdapter(v31_predictor=pred_both_missing.v31_fallback),
    )
    res = conn_both.analyze(image=Image.new("RGB", (64, 64)))
    ev = res["modality_evidence"][0]
    assert ev["processing_status"] == "error"
    assert ev["recognition_status"] == "unknown"
    assert ev["predicted_scientific_name"] == ""


def test_06_primary_init_exception_in_open_set_handler_falls_back() -> None:
    primary_err = {"ok": False, "model_id": "bioclip2_logreg_v3_2", "version": "3.2.0", "error": "Simulated init crash"}
    def fb_ok() -> dict[str, Any]:
        return {
            "ok": True, "model_id": "image_v3_1_efficientnet_b0", "score_kind": "dual_score",
            "dual_score": 0.72, "status": "known",
            "candidates": [{"gbif_taxon_key": "9451184", "scientific_name": "Pavo cristatus", "common_name": "Indian Peafowl", "probability": 0.72}],
        }
    ev = resolve_open_set("image", primary_err, fallback_fn=fb_ok)
    assert ev.processing_status == "ok"
    assert ev.recognition_status == "uncertain"
    assert ev.fallback_used is True
    assert ev.fallback_model_id == "image_v3_1_efficientnet_b0"
    assert ev.score_kind == "dual_score"
    assert "PRIMARY_MODEL_UNAVAILABLE_FALLBACK_USED" in ev.warnings


def test_07_backward_compatibility_text_audio_camtrap_and_fusion(default_conn: BaselineMultimodalConnector, v3_df: pd.DataFrame) -> None:
    # Text
    r_txt = default_conn.analyze(auto_item="Pavo cristatus", context={"event_id": "evt_10d"})
    assert r_txt["modality_evidence"][0]["model_id"] == "text_v3_tfidf_cosine_retrieval"
    assert r_txt["modality_evidence"][0]["recognition_status"] == "known"

    # Camera-trap
    p_cam = _pick_image(v3_df, "test", mod="camtrap")
    r_cam = default_conn.analyze(auto_item=p_cam, explicit_modality="camera_trap")
    assert r_cam["modality_evidence"][0]["input_modality"] == "image"
    assert r_cam["modality_evidence"][0]["source_submodality"] == "camera_trap"
    assert r_cam["modality_evidence"][0]["model_id"] == "bioclip2_logreg_v3_2"

    # Audio + unverified event fusion
    conn_aud = BaselineMultimodalConnector(
        image_predictor=default_conn.image_predictor,
        vision_fallback=default_conn.vision_fallback,
        text_predictor=default_conn.text_predictor,
        audio_adapter=AudioAdapter(backend=MockAudioBackend(label="Pavo cristatus", score=0.88, status="known")),
    )
    r_multi = conn_aud.analyze(text="Pavo cristatus", audio=Path("mock_call.wav"), same_event_verified=False)
    assert r_multi["event_link_verified"] is False
    assert r_multi["consensus_species"] == ""
    assert r_multi["status"] == "consistent_species_unverified_event"
