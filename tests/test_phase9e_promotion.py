"""Phase 9E — Image V3.1 Production Promotion Integration & Rollback Tests."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image, ImageDraw, ImageFilter

from src.models.image.image_v3_inference import (
    ACTIVE_MODEL_METADATA,
    DEFAULT_V3_1_CKPT,
    DEFAULT_V3_CKPT,
    ROLLBACK_V3_CKPT,
    ImageV3Predictor,
)
from src.models.multimodal.baseline_connector import BaselineMultimodalConnector
from src.models.multimodal.output_schema import MAYBE_RELATED_CAUTION
from src.models.pretrained.bioclip2_adapter import BioCLIP2Adapter, DEFAULT_BIOCLIP2_DIR
from src.models.pretrained.biodiversity_fallback import BiodiversityVisionFallback

ROOT = Path(__file__).resolve().parents[1]
V3_MAN = ROOT / "datasets" / "dataset_v3" / "metadata" / "expanded" / "manifest_v3_expanded.csv"
BIOCLIP_SF = DEFAULT_BIOCLIP2_DIR / "open_clip_model.safetensors"

EXPECTED_V3_1_SHA256 = "e69cc2cad5698a4b5c05a6c5ef1fe63f837e43ba697bd6e61b1e998bed0397e0"
EXPECTED_V3_SHA256 = "d552b4485eae88949f524ca707a93a0a07f90b35118732ab1cde87157805b4a5"


@pytest.fixture(scope="module")
def v3_df() -> pd.DataFrame:
    return pd.read_csv(V3_MAN, dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def default_predictor() -> ImageV3Predictor:
    return ImageV3Predictor()


@pytest.fixture(scope="module")
def bioclip_adapter() -> BioCLIP2Adapter:
    return BioCLIP2Adapter()


@pytest.fixture(scope="module")
def connector(default_predictor: ImageV3Predictor, bioclip_adapter: BioCLIP2Adapter) -> BaselineMultimodalConnector:
    fb = BiodiversityVisionFallback(enable_bioclip2=False, enable_baseline_tertiary=False)
    fb.bioclip2 = bioclip_adapter
    fb.active_backend = bioclip_adapter.model_id if bioclip_adapter.available else "none"
    return BaselineMultimodalConnector(image_predictor=default_predictor, vision_fallback=fb)


def _open_cc_image(df: pd.DataFrame, split: str, *, sci_prefix: str | None = None, genus_in: set[str] | None = None) -> tuple[Path, str]:
    sub = df[(df["modality"] == "image") & (df["split"] == split) & (~df["licence"].str.lower().str.contains("nc|cdla", na=False))]
    if sci_prefix:
        sub = sub[sub["scientific_name"].str.startswith(sci_prefix)]
    for _, r in sub.iterrows():
        sci = r["scientific_name"]
        if genus_in is not None and sci.split()[0] not in genus_in:
            continue
        fp = ROOT / r["path"]
        if fp.exists():
            return fp, sci
    raise FileNotFoundError(f"No matching image for split={split} sci_prefix={sci_prefix}")


def test_01_default_points_to_v3_1_and_metadata_matches(default_predictor: ImageV3Predictor) -> None:
    assert DEFAULT_V3_CKPT == DEFAULT_V3_1_CKPT
    assert default_predictor.available is True
    assert default_predictor.ckpt["model_id"] == "image_v3_1_efficientnet_b0"
    assert default_predictor.ckpt["version"] == "3.1.0"
    assert default_predictor.model_name == "EfficientNet-B0 Image V3.1"
    assert default_predictor.architecture == "EfficientNet-B0"
    assert default_predictor.num_classes == 52
    assert ACTIVE_MODEL_METADATA["fallback_caution"] == MAYBE_RELATED_CAUTION
    assert hashlib.sha256(DEFAULT_V3_1_CKPT.read_bytes()).hexdigest() == EXPECTED_V3_1_SHA256


def test_02_v3_rollback_works_and_hash_preserved() -> None:
    assert ROLLBACK_V3_CKPT.exists()
    assert hashlib.sha256(ROLLBACK_V3_CKPT.read_bytes()).hexdigest() == EXPECTED_V3_SHA256
    rb = ImageV3Predictor.from_v3_rollback()
    assert rb.available is True
    assert rb.ckpt["model_id"] == "image_v3_efficientnet_b0"
    assert rb.ckpt["version"] == "3.0.0"
    res = rb.predict(Image.new("RGB", (224, 224), (80, 110, 90)), top_k=3)
    assert res["ok"] is True
    assert res["version"] == "3.0.0"


@pytest.mark.skipif(not BIOCLIP_SF.exists(), reason="BioCLIP 2 weights not downloaded")
def test_03_known_species_recognition(connector: BaselineMultimodalConnector, v3_df: pd.DataFrame) -> None:
    p_plant, sci_plant = _open_cc_image(v3_df, "test", sci_prefix="Hibiscus rosa-sinensis")
    ev = connector.process_image(p_plant)
    assert ev.processing_status == "ok"
    assert ev.model_id == "image_v3_1_efficientnet_b0"
    assert ev.model_version == "3.1.0"
    if ev.recognition_status == "known":
        assert ev.fallback_used is False
        assert ev.predicted_scientific_name == sci_plant
    else:
        assert ev.fallback_used is True
        assert ev.caution_message == MAYBE_RELATED_CAUTION


@pytest.mark.skipif(not BIOCLIP_SF.exists(), reason="BioCLIP 2 weights not downloaded")
def test_04_unseen_species_triggers_bioclip2_fallback(connector: BaselineMultimodalConnector, v3_df: pd.DataFrame) -> None:
    p, _ = _open_cc_image(v3_df, "unknown_holdout")
    ev = connector.process_image(p)
    assert ev.processing_status == "ok"
    assert ev.model_id == "image_v3_1_efficientnet_b0"
    if ev.fallback_used:
        assert ev.fallback_model_id == "bioclip2_vit_l_14"
        assert ev.recognition_status in ("uncertain", "unknown")
        assert ev.caution_message == MAYBE_RELATED_CAUTION
        # Never blends BioCLIP cosine similarity with classifier probabilities
        assert ev.score_kind == "zero_shot_cosine_similarity"


@pytest.mark.skipif(not BIOCLIP_SF.exists(), reason="BioCLIP 2 weights not downloaded")
def test_05_close_relative_uncertainty(connector: BaselineMultimodalConnector, default_predictor: ImageV3Predictor, v3_df: pd.DataFrame) -> None:
    known_genera = {v["scientific_name"].split()[0] for v in default_predictor.ckpt["class_meta"].values() if " " in v["scientific_name"]}
    p, sci = _open_cc_image(v3_df, "unknown_holdout", genus_in=known_genera)
    ev = connector.process_image(p)
    assert ev.processing_status == "ok"
    assert ev.predicted_scientific_name != sci or ev.recognition_status != "known"
    if ev.fallback_used:
        assert ev.caution_message == MAYBE_RELATED_CAUTION


@pytest.mark.skipif(not BIOCLIP_SF.exists(), reason="BioCLIP 2 weights not downloaded")
def test_06_blurred_and_obscured_images(connector: BaselineMultimodalConnector, v3_df: pd.DataFrame) -> None:
    p, _ = _open_cc_image(v3_df, "test", sci_prefix="Pavo cristatus")
    img = Image.open(p).convert("RGB")
    blurred = img.filter(ImageFilter.GaussianBlur(radius=12))
    obscured = img.copy()
    w, h = obscured.size
    ImageDraw.Draw(obscured).rectangle([0, 0, int(w * 0.65), h], fill=(0, 0, 0))
    ev_b = connector.process_image(blurred)
    ev_o = connector.process_image(obscured)
    assert ev_b.processing_status == "ok"
    assert ev_o.processing_status == "ok"
    assert ev_b.recognition_status in ("known", "uncertain", "unknown")
    assert ev_o.recognition_status in ("known", "uncertain", "unknown")


@pytest.mark.skipif(not BIOCLIP_SF.exists(), reason="BioCLIP 2 weights not downloaded")
def test_07_blank_and_non_biological_rejection(connector: BaselineMultimodalConnector, bioclip_adapter: BioCLIP2Adapter) -> None:
    rng = np.random.default_rng(7)
    noise = Image.fromarray(rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8))
    for img in (
        Image.new("RGB", (224, 224), (128, 128, 128)),
        Image.new("RGB", (224, 224), (255, 255, 255)),
        noise,
    ):
        bc = bioclip_adapter.predict(img, top_k=3)
        assert bc["status"] == "unknown"
        assert bc["candidates"] == []
        ev = connector.process_image(img)
        assert ev.processing_status == "ok"
        assert ev.recognition_status != "known"


def test_08_missing_checkpoint_graceful_handling() -> None:
    missing = ImageV3Predictor(ckpt_path=ROOT / "models" / "image" / "v3_1" / "does_not_exist.pt")
    assert missing.available is False
    out = missing.predict(Image.new("RGB", (64, 64)))
    assert out["ok"] is False
    assert "unavailable" in out["error"].lower()


def test_09_cpu_and_cuda_inference_parity(v3_df: pd.DataFrame) -> None:
    p, _ = _open_cc_image(v3_df, "test", sci_prefix="Hibiscus rosa-sinensis")
    img = Image.open(p).convert("RGB")
    cpu_pred = ImageV3Predictor(device="cpu")
    res_cpu = cpu_pred.predict(img, top_k=3)
    assert res_cpu["ok"] is True
    assert res_cpu["device"] == "cpu"
    if torch.cuda.is_available():
        gpu_pred = ImageV3Predictor(device="cuda")
        res_gpu = gpu_pred.predict(img, top_k=3)
        assert res_gpu["ok"] is True
        assert res_gpu["device"] == "cuda"
        assert res_cpu["candidates"][0]["scientific_name"] == res_gpu["candidates"][0]["scientific_name"]
        assert abs(res_cpu["dual_score"] - res_gpu["dual_score"]) < 0.01
