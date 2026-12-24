"""Phase 9E — Production Inference Wrapper for Biodiversity Image Classifier.

Default active primary model: EfficientNet-B0 Image V3.1 (v3.1.0, 52 open-CC classes).
Rollback option preserved untouched: EfficientNet-B0 Image V3 (v3.0.0).
BioCLIP 2 fallback and exact caution "MAYBE RELATED TO THIS SPECIES" remain intact
via BaselineMultimodalConnector / open_set_handler (zero probability-similarity blending).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.models.image.image_v3_model import OUT_MODEL_DIR, ROOT, V3ImageNet

DEFAULT_V3_1_CKPT = ROOT / "models" / "image" / "v3_1" / "efficientnet_b0_v3_1_best.pt"
ROLLBACK_V3_CKPT = OUT_MODEL_DIR / "efficientnet_b0_v3_best.pt"
# Canonical default alias promoted in Phase 9E to Image V3.1 (V3 preserved at ROLLBACK_V3_CKPT).
DEFAULT_V3_CKPT = DEFAULT_V3_1_CKPT

ACTIVE_MODEL_METADATA: dict[str, Any] = {
    "model_name": "EfficientNet-B0 Image V3.1",
    "model_id": "image_v3_1_efficientnet_b0",
    "version": "3.1.0",
    "architecture": "EfficientNet-B0",
    "num_classes": 52,
    "training_data": "approved existing Image V3 dataset and splits (Dataset V3 open-CC CC0/CC-BY/CC-BY-SA only)",
    "default_checkpoint": "models/image/v3_1/efficientnet_b0_v3_1_best.pt",
    "rollback_checkpoint": "models/image/v3/efficientnet_b0_v3_best.pt",
    "fallback_caution": "MAYBE RELATED TO THIS SPECIES",
}


class ImageV3Predictor:
    def __init__(self, ckpt_path: Path = DEFAULT_V3_1_CKPT, device: str | None = None) -> None:
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.ckpt_path = Path(ckpt_path)
        self.available = False
        self.unavailable_reason = ""
        self.model: V3ImageNet | None = None
        self.ckpt: dict[str, Any] = {}
        self.tf = None
        self.centroids: np.ndarray | None = None
        self.model_name = ACTIVE_MODEL_METADATA["model_name"]
        self.architecture = ACTIVE_MODEL_METADATA["architecture"]
        self.num_classes = ACTIVE_MODEL_METADATA["num_classes"]
        self.training_data = ACTIVE_MODEL_METADATA["training_data"]
        if self.ckpt_path.exists():
            ckpt = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)
            dropout = float(ckpt.get("dropout", 0.3))
            net = V3ImageNet(len(ckpt["class_keys"]), pretrained=False, dropout=dropout)
            net.load_state_dict(ckpt["state_dict"])
            net.to(self.device).eval()
            self.ckpt = ckpt
            self.model = net
            self.centroids = ckpt["centroids"].float().cpu().numpy()
            self.num_classes = len(ckpt["class_keys"])
            ver = str(ckpt.get("version", ""))
            self.model_name = "EfficientNet-B0 Image V3.1" if ver.startswith("3.1") else f"EfficientNet-B0 Image V{ver or '3'}"
            sz = int(ckpt.get("img_size", 224))
            self.tf = transforms.Compose([
                transforms.Resize(int(round(sz * 256 / 224))),
                transforms.CenterCrop(sz),
                transforms.ToTensor(),
                transforms.Normalize(ckpt["norm_mean"], ckpt["norm_std"]),
            ])
            self.available = True
        else:
            self.unavailable_reason = f"Image checkpoint unavailable at {self.ckpt_path}"

    @classmethod
    def from_v3_rollback(cls, device: str | None = None) -> "ImageV3Predictor":
        """Explicit rollback constructor loading the preserved Image V3 baseline checkpoint."""
        return cls(ckpt_path=ROLLBACK_V3_CKPT, device=device)

    @torch.no_grad()
    def predict(self, image: Image.Image, top_k: int = 5) -> dict[str, Any]:
        if not self.available or self.model is None or self.tf is None or self.centroids is None:
            return {
                "ok": False,
                "model_id": ACTIVE_MODEL_METADATA["model_id"],
                "version": ACTIVE_MODEL_METADATA["version"],
                "error": self.unavailable_reason or f"Image checkpoint unavailable at {self.ckpt_path}",
            }
        x = self.tf(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
            logits, emb = self.model(x)
            probs = torch.softmax(logits, dim=1)
        p_np = probs[0].float().cpu().numpy()
        e_np = emb[0].float().cpu().numpy()
        cos_all = e_np @ self.centroids.T
        max_cos = float(np.max(cos_all))
        top_msp = float(np.max(p_np))
        dual = 0.5 * top_msp + 0.5 * max(0.0, min(1.0, max_cos))
        entropy = float(-np.sum(p_np * np.log(p_np + 1e-9)))
        keys = self.ckpt["class_keys"]
        meta = self.ckpt["class_meta"]
        order = np.argsort(p_np)[::-1][:top_k]
        cos_order = np.argsort(cos_all)[::-1][:top_k]
        candidates = [
            {
                "gbif_taxon_key": keys[int(i)],
                "scientific_name": meta[keys[int(i)]]["scientific_name"],
                "common_name": meta[keys[int(i)]]["common_name"],
                "group": meta[keys[int(i)]]["group"],
                "probability": round(float(p_np[int(i)]), 4),
                "embedding_cosine": round(float(cos_all[int(i)]), 4),
            }
            for i in order
        ]
        nearest_emb = [
            {
                "gbif_taxon_key": keys[int(i)],
                "scientific_name": meta[keys[int(i)]]["scientific_name"],
                "common_name": meta[keys[int(i)]]["common_name"],
                "similarity": round(float(cos_all[int(i)]), 4),
            }
            for i in cos_order
        ]
        thr = float(self.ckpt["val_calibrated_dual_threshold"])
        status = "known" if dual >= thr else ("uncertain" if dual >= thr * 0.80 else "unknown")
        return {
            "ok": True,
            "model_id": self.ckpt["model_id"],
            "model_name": self.model_name,
            "version": self.ckpt["version"],
            "architecture": self.architecture,
            "num_classes": self.num_classes,
            "training_data": self.training_data,
            "checkpoint_path": str(self.ckpt_path),
            "device": str(self.device),
            "status": status,
            "top_probability": round(top_msp, 4),
            "max_cosine_similarity": round(max_cos, 4),
            "dual_score": round(dual, 4),
            "val_calibrated_threshold": round(thr, 4),
            "predictive_entropy": round(entropy, 4),
            "candidates": candidates,
            "nearest_embedding_candidates": nearest_emb,
            "min_candidate_cosine": float(self.ckpt.get("min_candidate_cosine", 0.35)),
            "embedding": e_np,
        }
