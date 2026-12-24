"""Frozen BioCLIP 2 + Class-Weighted LogReg (C=100.0) Primary Image Predictor
with Image V3.1 (EfficientNet-B0 v3.1.0) Preserved as Fallback.

Uses frozen MSP threshold calibrated strictly on val + ood_val (0.931928).
Below threshold returns status="unknown / needs expert review" and invokes V3.1
as fallback without blending probabilities/scores across models.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
from torchvision import transforms

from src.models.image.image_v3_inference import DEFAULT_V3_1_CKPT, ImageV3Predictor

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BIOCLIP_DIR = ROOT / "models" / "pretrained" / "bioclip2"
DEFAULT_LOGREG_BUNDLE = ROOT / "models" / "image" / "v3_2_bioclip_lr" / "bioclip2_logreg_v3_2_prod.joblib"


class BioCLIP2LogRegPredictor:
    def __init__(
        self,
        bundle_path: Path = DEFAULT_LOGREG_BUNDLE,
        bioclip_dir: Path = DEFAULT_BIOCLIP_DIR,
        v31_ckpt: Path = DEFAULT_V3_1_CKPT,
        device: str | None = None,
    ) -> None:
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.bundle_path = Path(bundle_path)
        self.bioclip_dir = Path(bioclip_dir)
        self.available = False
        self.unavailable_reason = ""
        self.bundle: dict[str, Any] = {}
        self.ckpt: dict[str, Any] = {}
        self.bc_model = None
        self.bc_tf = None
        self.v31_fallback = ImageV3Predictor(ckpt_path=v31_ckpt, device=str(self.device))

        sf_p = self.bioclip_dir / "open_clip_model.safetensors"
        cfg_p = self.bioclip_dir / "open_clip_config.json"
        if not self.bundle_path.exists() or not sf_p.exists() or not cfg_p.exists():
            self.unavailable_reason = f"Missing BioCLIP 2 + LogReg assets ({self.bundle_path})"
            return

        self.bundle = joblib.load(self.bundle_path)
        self.ckpt = {
            "model_id": self.bundle.get("model_id", "bioclip2_logreg_v3_2"),
            "version": self.bundle.get("version", "3.2.0-bioclip-lr"),
        }
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        m_cfg = cfg.get("model_cfg") or {}
        pp_cfg = cfg.get("preprocess_cfg") or {}
        mean = pp_cfg.get("mean") or [0.48145466, 0.4578275, 0.40821073]
        std = pp_cfg.get("std") or [0.26862954, 0.26130258, 0.27577711]
        sz = m_cfg.get("vision_cfg", {}).get("image_size", 224)

        self.bc_tf = transforms.Compose([
            transforms.Resize(sz, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(sz),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
        bc_model = open_clip.create_model(
            "ViT-L-14",
            pretrained=None,
            force_custom_text=bool(m_cfg.get("custom_text", False)),
            precision="fp16" if self.device.type == "cuda" else "fp32",
        )
        bc_model.load_state_dict(load_file(str(sf_p), device="cpu"), strict=True)
        self.bc_model = bc_model.to(self.device).eval()
        self.available = True

    @torch.no_grad()
    def _score_primary(self, image: Image.Image, top_k: int = 3) -> dict[str, Any]:
        """Run frozen BioCLIP 2 + LogReg forward pass without invoking fallback."""
        x = self.bc_tf(image.convert("RGB")).unsqueeze(0).to(self.device)
        if self.device.type == "cuda":
            x = x.half()
        with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
            emb = self.bc_model.encode_image(x)
            emb = F.normalize(emb.float(), p=2, dim=1)
        emb_np = emb.cpu().numpy()

        clf = self.bundle["classifier"]
        probs = clf.predict_proba(emb_np)[0]
        centroids = self.bundle["centroids"]
        cos_all = (emb_np @ centroids.T)[0]

        keys = self.bundle["class_keys"]
        meta = self.bundle["class_meta"]
        thr = float(self.bundle["ood_threshold"])
        top_msp = float(np.max(probs))
        max_cos = float(np.max(cos_all))
        entropy = float(-np.sum(probs * np.log(probs + 1e-9)))
        order = np.argsort(probs)[::-1][:top_k]

        preds = [
            {
                "gbif_taxon_key": keys[int(i)],
                "scientific_name": meta[keys[int(i)]]["scientific_name"],
                "common_name": meta[keys[int(i)]]["common_name"],
                "group": meta[keys[int(i)]]["group"],
                "confidence": round(float(probs[int(i)]), 4),
                "centroid_cosine": round(float(cos_all[int(i)]), 4),
            }
            for i in order
        ]
        return {
            "preds": preds,
            "thr": thr,
            "top_msp": top_msp,
            "max_cos": max_cos,
            "entropy": entropy,
            "below_thr": top_msp < thr,
        }

    @torch.no_grad()
    def predict_primary_for_connector(self, image: Image.Image, top_k: int = 5) -> dict[str, Any]:
        """Connector-compatible primary output (never mixes fallback into primary dict)."""
        if not self.available or self.bc_model is None or self.bc_tf is None:
            return {
                "ok": False,
                "model_id": "bioclip2_logreg_v3_2",
                "model_name": "Frozen BioCLIP 2 + Class-Weighted LogReg (C=100.0)",
                "version": "3.2.0-bioclip-lr",
                "error": self.unavailable_reason or "BioCLIP 2 + LogReg unavailable",
            }
        sc = self._score_primary(image, top_k=top_k)
        below_thr = sc["below_thr"]
        return {
            "ok": True,
            "model_id": self.bundle["model_id"],
            "model_name": self.bundle["model_name"],
            "version": self.bundle["version"],
            "C": float(self.bundle["C"]),
            "ood_method": self.bundle["ood_method"],
            "ood_threshold": round(sc["thr"], 6),
            "num_classes": len(self.bundle["class_keys"]),
            "status": "unknown" if below_thr else "known",
            "unknown_outcome": "unknown / needs expert review" if below_thr else "",
            "top_score": round(sc["top_msp"], 4),
            "score_kind": "softmax_probability",
            "max_centroid_cosine": round(sc["max_cos"], 4),
            "predictive_entropy": round(sc["entropy"], 4),
            "candidates": [
                {
                    "gbif_taxon_key": p["gbif_taxon_key"],
                    "scientific_name": p["scientific_name"],
                    "common_name": p["common_name"],
                    "group": p["group"],
                    "score": p["confidence"],
                    "score_kind": "softmax_probability",
                    "source_model": self.bundle["model_id"],
                    "source_role": "primary",
                }
                for p in sc["preds"]
            ],
            "nearest_embedding_candidates": [
                {
                    "gbif_taxon_key": p["gbif_taxon_key"],
                    "scientific_name": p["scientific_name"],
                    "common_name": p["common_name"],
                    "similarity": p["centroid_cosine"],
                }
                for p in sc["preds"]
            ],
            "min_candidate_cosine": 0.35,
            "warnings": (
                ["Unknown observation (MSP below frozen 0.931928 threshold): unknown / needs expert review."]
                if below_thr else []
            ),
        }

    @torch.no_grad()
    def predict(self, image: Image.Image, top_k: int = 3) -> dict[str, Any]:
        if not self.available or self.bc_model is None or self.bc_tf is None:
            err_msg = self.unavailable_reason or "BioCLIP 2 + LogReg unavailable"
            if self.v31_fallback.available:
                v31_res = self.v31_fallback.predict(image, top_k=top_k)
                if v31_res.get("ok"):
                    fb_cands = v31_res.get("candidates", [])
                    return {
                        "ok": True,
                        "primary_unavailable": True,
                        "status": "unknown / needs expert review",
                        "recognition_status": "uncertain",
                        "needs_expert_review": True,
                        "model_id": v31_res.get("model_id", "image_v3_1_efficientnet_b0"),
                        "model_name": v31_res.get("model_name", "EfficientNet-B0 Image V3.1"),
                        "model_backbone": "Image V3.1 fallback (primary BioCLIP 2 + LogReg unavailable)",
                        "score_kind": "dual_score",
                        "top1_confidence": v31_res.get("dual_score", 0.0),
                        "dual_score": v31_res.get("dual_score", 0.0),
                        "rejection_threshold": float(self.bundle.get("ood_threshold", 0.931928)) if self.bundle else 0.931928,
                        "ood_method": "fallback_dual_score",
                        "predictions": fb_cands,
                        "fallback_used": True,
                        "fallback_model_id": v31_res.get("model_id", "image_v3_1_efficientnet_b0"),
                        "fallback_version": v31_res.get("version", "3.1.0"),
                        "fallback_v31": {
                            "model_id": v31_res.get("model_id", "image_v3_1_efficientnet_b0"),
                            "version": v31_res.get("version", "3.1.0"),
                            "status": "uncertain",
                            "score_kind": "dual_score",
                            "dual_score": v31_res.get("dual_score", 0.0),
                            "candidates": fb_cands,
                        },
                        "warnings": ["PRIMARY_MODEL_UNAVAILABLE_FALLBACK_USED", err_msg],
                    }
            return {
                "ok": False,
                "primary_unavailable": True,
                "error": err_msg,
                "warnings": [err_msg],
            }

        sc = self._score_primary(image, top_k=top_k)
        below_thr = sc["below_thr"]
        status = "unknown / needs expert review" if below_thr else "KNOWN_SPECIES"

        v31_fallback_out: dict[str, Any] = {}
        if below_thr and self.v31_fallback.available:
            v31_res = self.v31_fallback.predict(image, top_k=top_k)
            if v31_res.get("ok"):
                v31_fallback_out = {
                    "model_id": v31_res.get("model_id", "image_v3_1_efficientnet_b0"),
                    "version": v31_res.get("version", "3.1.0"),
                    "status": v31_res.get("status", "unknown"),
                    "dual_score": v31_res.get("dual_score", 0.0),
                    "candidates": v31_res.get("candidates", []),
                }

        return {
            "ok": True,
            "status": status,
            "needs_expert_review": below_thr,
            "model_id": self.bundle["model_id"],
            "model_name": self.bundle["model_name"],
            "model_backbone": "BioCLIP 2 (ViT-L-14 frozen) + Class-Weighted LogReg (C=100.0)",
            "top1_confidence": round(sc["top_msp"], 4),
            "max_centroid_cosine": round(sc["max_cos"], 4),
            "rejection_threshold": round(sc["thr"], 4),
            "ood_method": self.bundle["ood_method"],
            "predictive_entropy": round(sc["entropy"], 4),
            "predictions": sc["preds"],
            "fallback_used": below_thr and bool(v31_fallback_out),
            "fallback_v31": v31_fallback_out,
        }
