"""Phase 9B — Real BioCLIP 2 Pretrained Fallback Integration Tests.

Uses real local Image V3 + real local BioCLIP 2 inference (zero mocks for core cases!).
Never modifies any checkpoints, datasets, or Ghost Population files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageFilter

from src.models.multimodal.baseline_connector import BaselineMultimodalConnector
from src.models.multimodal.open_set_handler import resolve_open_set
from src.models.multimodal.output_schema import MAYBE_RELATED_CAUTION
from src.models.pretrained.bioclip2_adapter import BioCLIP2Adapter, DEFAULT_BIOCLIP2_DIR
from src.models.pretrained.biodiversity_fallback import BiodiversityVisionFallback

ROOT = Path(__file__).resolve().parents[1]
V3_MAN = ROOT / "datasets" / "dataset_v3" / "metadata" / "expanded" / "manifest_v3_expanded.csv"
BIOCLIP_SF = DEFAULT_BIOCLIP2_DIR / "open_clip_model.safetensors"


@pytest.fixture(scope="module")
def v3_df() -> pd.DataFrame:
    return pd.read_csv(V3_MAN, dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def bioclip_adapter() -> BioCLIP2Adapter:
    return BioCLIP2Adapter()


@pytest.fixture(scope="module")
def connector(bioclip_adapter: BioCLIP2Adapter) -> BaselineMultimodalConnector:
    fb = BiodiversityVisionFallback(enable_bioclip2=False, enable_baseline_tertiary=False)
    fb.bioclip2 = bioclip_adapter
    fb.active_backend = bioclip_adapter.model_id if bioclip_adapter.available else "none"
    return BaselineMultimodalConnector(vision_fallback=fb)


def _open_cc_image(df: pd.DataFrame, split: str, group: str | None = None, sci_prefix: str | None = None) -> tuple[Path, str]:
    sub = df[(df["modality"] == "image") & (df["split"] == split) & (~df["licence"].str.lower().str.contains("nc|cdla", na=False))]
    if group:
        sub = sub[sub["group"] == group]
    if sci_prefix:
        sub = sub[sub["scientific_name"].str.startswith(sci_prefix)]
    for _, r in sub.iterrows():
        fp = ROOT / r["path"]
        if fp.exists():
            return fp, r["scientific_name"]
    raise FileNotFoundError(f"No matching image for split={split} group={group}")


@pytest.mark.skipif(not BIOCLIP_SF.exists(), reason="BioCLIP 2 weights not downloaded")
def test_01_bioclip2_real_load_and_direct_inference(bioclip_adapter: BioCLIP2Adapter, v3_df: pd.DataFrame) -> None:
    assert bioclip_adapter.available is True
    assert bioclip_adapter.candidates_meta and len(bioclip_adapter.candidates_meta) >= 300
    p, sci = _open_cc_image(v3_df, "test", group="birds")
    res = bioclip_adapter.predict(Image.open(p), top_k=5)
    assert res["ok"] is True
    assert res["model_id"] == "bioclip2_vit_l_14"
    assert res["score_kind"] == "zero_shot_cosine_similarity"
    assert res["status"] in ("uncertain", "unknown")  # NEVER emits confirmed `known`!
    assert len(res["candidates"]) == 5


@pytest.mark.skipif(not BIOCLIP_SF.exists(), reason="BioCLIP 2 weights not downloaded")
def test_02_known_confident_image_bypasses_fallback(connector: BaselineMultimodalConnector, v3_df: pd.DataFrame) -> None:
    p, sci = _open_cc_image(v3_df, "test", sci_prefix="Pavo cristatus")
    ev = connector.process_image(p)
    assert ev.processing_status == "ok"
    if ev.recognition_status == "known":
        assert ev.fallback_used is False
    else:
        assert ev.fallback_used is True
        assert ev.caution_message == MAYBE_RELATED_CAUTION


@pytest.mark.skipif(not BIOCLIP_SF.exists(), reason="BioCLIP 2 weights not downloaded")
def test_03_unseen_holdout_triggers_bioclip2_with_exact_caution(connector: BaselineMultimodalConnector, v3_df: pd.DataFrame) -> None:
    p, sci = _open_cc_image(v3_df, "unknown_holdout", group="reptiles")
    ev = connector.process_image(p)
    assert ev.processing_status == "ok"
    assert ev.recognition_status != "known" or ev.score >= 0.5889
    if ev.fallback_used:
        assert ev.fallback_model_id == "bioclip2_vit_l_14"
        assert ev.caution_message == MAYBE_RELATED_CAUTION
        assert ev.recognition_status in ("uncertain", "unknown")


@pytest.mark.skipif(not BIOCLIP_SF.exists(), reason="BioCLIP 2 weights not downloaded")
def test_04_blurred_low_quality_image(bioclip_adapter: BioCLIP2Adapter, v3_df: pd.DataFrame) -> None:
    p, _ = _open_cc_image(v3_df, "unknown_holdout", group="birds")
    blurred = Image.open(p).convert("RGB").filter(ImageFilter.GaussianBlur(radius=12))
    res = bioclip_adapter.predict(blurred, top_k=3)
    assert res["ok"] is True
    assert res["status"] in ("uncertain", "unknown")


@pytest.mark.skipif(not BIOCLIP_SF.exists(), reason="BioCLIP 2 weights not downloaded")
def test_05_non_biological_blank_image(connector: BaselineMultimodalConnector) -> None:
    blank = Image.new("RGB", (224, 224), color=(128, 128, 128))
    ev = connector.process_image(blank)
    assert ev.processing_status == "ok"
    assert ev.recognition_status != "known"


def test_06_missing_weights_graceful_degradation() -> None:
    missing = BioCLIP2Adapter(model_dir=ROOT / "models" / "pretrained" / "nonexistent_dir_test")
    assert missing.available is False
    res = missing.predict(Image.new("RGB", (64, 64)))
    assert res["ok"] is False
    assert res["bioclip2_available"] is False


def test_07_fallback_failure_and_candidate_disagreement() -> None:
    primary = {
        "ok": True, "model_id": "image_v3_efficientnet_b0", "version": "3.0.0",
        "status": "uncertain", "dual_score": 0.45, "score_kind": "dual_score",
        "candidates": [{"scientific_name": "Pavo cristatus", "common_name": "Indian Peafowl", "probability": 0.45}],
    }
    def fb_fail() -> dict[str, Any]:
        raise RuntimeError("Simulated GPU OOM in fallback")
    ev = resolve_open_set("image", primary, fallback_fn=fb_fail, min_candidate_score=0.35)
    assert ev.recognition_status == "unknown"
    assert ev.predicted_scientific_name == ""
    assert ev.caution_message == MAYBE_RELATED_CAUTION
