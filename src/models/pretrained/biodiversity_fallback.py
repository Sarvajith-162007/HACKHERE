"""Phase 9B — Pretrained Vision Fallback Specialist (BioCLIP 2 Primary + Local Baseline Tertiary).

Path note: kept at src/models/pretrained/biodiversity_fallback.py (actual repo location
created in Phase 9A). Uses verified BioCLIP 2 (imageomics/bioclip-2, MIT) when available
locally under models/pretrained/bioclip2/; falls back gracefully to the preserved read-only
22-species EfficientNet-B0 baseline ONLY if BioCLIP 2 is unavailable or fails.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.models.pretrained.bioclip2_adapter import BioCLIP2Adapter, DEFAULT_BIOCLIP2_DIR

ROOT = Path(__file__).resolve().parents[3]
BASELINE_22_CKPT = ROOT / "models" / "unified" / "biodiversity_22_best.pt"


def check_pretrained_vision_availability() -> dict[str, Any]:
    return {
        "bioclip2_open_clip_installed": importlib.util.find_spec("open_clip") is not None,
        "bioclip2_local_weights_present": (DEFAULT_BIOCLIP2_DIR / "open_clip_model.safetensors").exists(),
        "dinov2_timm_installed": importlib.util.find_spec("timm") is not None,
        "local_baseline_22_checkpoint": BASELINE_22_CKPT.exists(),
    }


class BiodiversityVisionFallback:
    """BioCLIP 2 zero-shot taxonomic fallback -> preserved 22-spp baseline tertiary fallback."""

    def __init__(
        self,
        enable_bioclip2: bool = True,
        bioclip2_dir: Path = DEFAULT_BIOCLIP2_DIR,
        device: str | None = None,
        enable_baseline_tertiary: bool = True,
    ) -> None:
        self.avail = check_pretrained_vision_availability()
        self.bioclip2: BioCLIP2Adapter | None = None
        self.active_backend = "none"
        self.unavailable_reason = ""
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self._baseline_net = None
        self._baseline_ckpt = None
        self._baseline_tf = None

        if enable_bioclip2:
            adapter = BioCLIP2Adapter(model_dir=bioclip2_dir, device=device)
            if adapter.available:
                self.bioclip2 = adapter
                self.active_backend = adapter.model_id
            else:
                self.unavailable_reason = adapter.unavailable_reason
        else:
            self.unavailable_reason = "BioCLIP 2 disabled by caller."

        if enable_baseline_tertiary and BASELINE_22_CKPT.exists():
            from src.training.vision_trainer import build_backbone
            ckpt = torch.load(BASELINE_22_CKPT, map_location=self.device, weights_only=False)
            net = build_backbone(ckpt["backbone"], len(ckpt["class_names"]), pretrained=False)
            net.load_state_dict(ckpt["state_dict"])
            net.to(self.device).eval()
            sz = int(ckpt.get("img_size", 224))
            self._baseline_ckpt = ckpt
            self._baseline_net = net
            self._baseline_tf = transforms.Compose([
                transforms.Resize(int(sz * 1.14)),
                transforms.CenterCrop(sz),
                transforms.ToTensor(),
                transforms.Normalize(ckpt["norm_mean"], ckpt["norm_std"]),
            ])
            if self.active_backend == "none":
                self.active_backend = "baseline_efficientnet_b0_22spp_fallback"

    @torch.no_grad()
    def predict(self, image: Image.Image, top_k: int = 5) -> dict[str, Any]:
        # Primary fallback: BioCLIP 2 zero-shot taxonomic matching
        if self.bioclip2 is not None and self.bioclip2.available:
            res = self.bioclip2.predict(image, top_k=top_k)
            if res.get("ok"):
                return res
            self.unavailable_reason = str(res.get("reason", "bioclip2_inference_failed"))

        # Tertiary fallback: preserved 22-spp baseline read-only (only if BioCLIP 2 unavailable/failed!)
        if self._baseline_net is None or self._baseline_ckpt is None or self._baseline_tf is None:
            return {
                "ok": False,
                "model_id": "none",
                "bioclip2_available": False,
                "reason": self.unavailable_reason or "No fallback vision backend available locally.",
                "candidates": [],
            }
        x = self._baseline_tf(image.convert("RGB")).unsqueeze(0).to(self.device)
        probs = torch.softmax(self._baseline_net(x), dim=1)[0].cpu().numpy()
        names = self._baseline_ckpt["class_names"]
        meta = self._baseline_ckpt.get("species_meta", {})
        order = np.argsort(probs)[::-1][:top_k]
        candidates = [
            {
                "scientific_name": names[int(i)],
                "common_name": meta.get(names[int(i)], {}).get("common_name", ""),
                "score": round(float(probs[int(i)]), 4),
            }
            for i in order
        ]
        top_s = candidates[0]["score"] if candidates else 0.0
        status = "uncertain" if top_s >= 0.70 else "unknown"
        return {
            "ok": True,
            "model_id": "baseline_efficientnet_b0_22spp_fallback",
            "bioclip2_available": False,
            "unavailable_reason": self.unavailable_reason,
            "status": status,
            "top_score": round(top_s, 4),
            "score_kind": "fallback_softmax_uncalibrated",
            "candidates": candidates,
            "warnings": [
                f"BioCLIP 2 unavailable ({self.unavailable_reason}); used preserved 22-spp baseline as tertiary fallback ONLY.",
                "Pretrained/fallback predictions must NOT be treated as ground-truth species IDs.",
            ],
        }
