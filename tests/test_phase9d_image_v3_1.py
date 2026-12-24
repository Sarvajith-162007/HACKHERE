"""Phase 9D — Unit & Preservation Tests for Image V3.1 (EfficientNet-B0)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image

from src.models.image.image_v3_1_model import compute_capped_sqrt_weights
from src.models.image.image_v3_inference import ImageV3Predictor

ROOT = Path(__file__).resolve().parents[1]
V3_CKPT = ROOT / "models" / "image" / "v3" / "efficientnet_b0_v3_best.pt"
V3_1_DIR = ROOT / "models" / "image" / "v3_1"
V3_1_CKPT = V3_1_DIR / "efficientnet_b0_v3_1_best.pt"
V3_1_HIST = V3_1_DIR / "training_history.csv"
V3_1_METRICS = V3_1_DIR / "metrics.json"
V3_1_PER_CLASS = V3_1_DIR / "test_per_class_metrics.csv"

EXPECTED_V3_SHA256 = "d552b4485eae88949f524ca707a93a0a07f90b35118732ab1cde87157805b4a5"


def test_01_capped_sqrt_weights_ratio_bounded_train_only() -> None:
    # Extreme imbalance mirroring V3: 1 vs 174 samples across 52 classes
    indices = [0] * 1 + [1] * 174 + [i for i in range(2, 52) for _ in range(23)]
    w, ratio = compute_capped_sqrt_weights(indices, num_classes=52, lo=0.5, hi=4.0)
    assert w.shape == (52,)
    assert float(w.min()) >= 0.5 - 1e-6
    assert float(w.max()) <= 4.0 + 1e-6
    assert ratio <= 8.0 + 1e-6
    assert w[0] > w[1]


def test_02_image_v3_checkpoint_preserved_sha256() -> None:
    assert V3_CKPT.exists(), "Baseline Image V3 checkpoint missing!"
    sha = hashlib.sha256(V3_CKPT.read_bytes()).hexdigest()
    assert sha == EXPECTED_V3_SHA256


@pytest.mark.skipif(not V3_1_CKPT.exists(), reason="Image V3.1 checkpoint not yet trained")
def test_03_v3_1_checkpoint_loads_and_flags_cylindroiulus() -> None:
    ckpt = torch.load(V3_1_CKPT, map_location="cpu", weights_only=False)
    assert ckpt["model_id"] == "image_v3_1_efficientnet_b0"
    assert ckpt["version"] == "3.1.0"
    assert len(ckpt["class_keys"]) == 52
    underrep = ckpt.get("underrepresented_classes_train_lt_5", [])
    cyl = [u for u in underrep if u.get("gbif_taxon_key") == "1013651"]
    assert len(cyl) == 1
    assert cyl[0]["scientific_name"] == "Cylindroiulus punctatus"
    assert cyl[0]["train_count"] == 1

    # Confirm ImageV3Predictor loads V3.1 cleanly and returns valid schema
    pred = ImageV3Predictor(ckpt_path=V3_1_CKPT)
    assert pred.available is True
    out = pred.predict(Image.new("RGB", (224, 224), (100, 120, 80)), top_k=5)
    assert out["ok"] is True
    assert out["model_id"] == "image_v3_1_efficientnet_b0"
    assert len(out["candidates"]) == 5


@pytest.mark.skipif(not V3_1_HIST.exists(), reason="Image V3.1 history not yet written")
def test_04_training_history_logs_val_loss_every_epoch() -> None:
    df = pd.read_csv(V3_1_HIST)
    assert len(df) >= 3
    for col in ("epoch", "stage", "train_loss", "val_loss", "train_acc", "val_acc"):
        assert col in df.columns
        assert df[col].notna().all()
    assert (df["val_loss"] > 0).all()
    assert (df["stage"].isin([1, 2])).all()


@pytest.mark.skipif(not V3_1_PER_CLASS.exists(), reason="Image V3.1 per-class metrics missing")
def test_05_per_class_and_metrics_consistency() -> None:
    pc = pd.read_csv(V3_1_PER_CLASS, dtype={"gbif_taxon_key": str})
    assert len(pc) == 52
    cyl = pc[pc["gbif_taxon_key"] == "1013651"]
    assert len(cyl) == 1
    assert bool(cyl.iloc[0]["insufficiently_represented"]) is True
    assert int(cyl.iloc[0]["train_count"]) == 1

    m = json.loads(V3_1_METRICS.read_text(encoding="utf-8"))
    assert m["checkpoint"] == "models/image/v3_1/efficientnet_b0_v3_1_best.pt"
    assert m["splits"] == {"train": 2953, "val": 375, "test": 417, "ood_val": 692, "ood_test": 1208}
