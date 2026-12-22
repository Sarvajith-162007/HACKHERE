"""End-to-end multimodal biodiversity inference engine (Vision + Audio + Ecological Knowledge)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.training.audio_training import SmallBioacousticCNN, _decode_to_mono_wav_array, waveform_to_logmel
from src.training.vision_trainer import PROJECT_ROOT, build_backbone

UNIFIED_MODEL = PROJECT_ROOT / "models" / "unified" / "biodiversity_22_best.pt"
AUDIO_MODEL = PROJECT_ROOT / "models" / "audio" / "final" / "audio_best.pt"


def _load_ecological_profiles() -> dict[str, dict[str, Any]]:
    profiles: dict[str, dict[str, Any]] = {}
    wiki_dir = PROJECT_ROOT / "datasets" / "phase6_acquisition" / "text" / "wikipedia_full_extracts"
    if wiki_dir.exists():
        for p in wiki_dir.glob("*.json"):
            try:
                blob = json.loads(p.read_text(encoding="utf-8"))
                sci = blob.get("scientific_name", "")
                if sci:
                    profiles[sci] = {
                        "common_name": blob.get("common_name", ""),
                        "kingdom": blob.get("kingdom", ""),
                        "category": blob.get("category", ""),
                        "summary": (blob.get("full_plaintext_extract") or "")[:900],
                        "source_url": blob.get("source_url", ""),
                        "licence": blob.get("licence", "CC-BY-SA 4.0"),
                    }
            except Exception:
                pass
    p5a_sp = PROJECT_ROOT / "datasets" / "metadata" / "phase5a_species_coverage_update.csv"
    if p5a_sp.exists():
        with p5a_sp.open("r", encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                sci = r.get("scientific_name", "")
                if sci:
                    prof = profiles.setdefault(sci, {"common_name": r.get("common_name", "")})
                    prof["globi_interactions"] = int(r.get("phase5a_globi_interactions_acquired") or 0)
    tax_csv = PROJECT_ROOT / "datasets" / "text" / "taxonomy.csv"
    if tax_csv.exists():
        with tax_csv.open("r", encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                sci = r.get("scientific_name_shortlist", "")
                if sci and "taxonomy" not in profiles.get(sci, {}):
                    profiles.setdefault(sci, {})["taxonomy"] = {
                        "kingdom": r.get("kingdom", ""),
                        "phylum": r.get("phylum", ""),
                        "class": r.get("class_name", ""),
                        "order": r.get("order", ""),
                        "family": r.get("family", ""),
                        "genus": r.get("genus", ""),
                        "source": r.get("dataset_source", ""),
                    }
    return profiles


class BiodiversityPredictor:
    def __init__(self, vision_path: Path = UNIFIED_MODEL, audio_path: Path = AUDIO_MODEL) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.profiles = _load_ecological_profiles()
        self.vision_ckpt = None
        self.vision_model = None
        self.vision_tf = None
        if vision_path.exists():
            ckpt = torch.load(vision_path, map_location=self.device, weights_only=False)
            net = build_backbone(ckpt["backbone"], len(ckpt["class_names"]), pretrained=False)
            net.load_state_dict(ckpt["state_dict"])
            net.to(self.device).eval()
            self.vision_ckpt = ckpt
            self.vision_model = net
            sz = ckpt.get("img_size", 224)
            self.vision_tf = transforms.Compose([
                transforms.Resize(int(sz * 1.14)),
                transforms.CenterCrop(sz),
                transforms.ToTensor(),
                transforms.Normalize(ckpt["norm_mean"], ckpt["norm_std"]),
            ])

        self.audio_ckpt = None
        self.audio_model = None
        if audio_path.exists():
            ackpt = torch.load(audio_path, map_location=self.device, weights_only=False)
            anet = SmallBioacousticCNN(len(ackpt["class_names"]))
            anet.load_state_dict(ackpt["state_dict"])
            anet.to(self.device).eval()
            self.audio_ckpt = ackpt
            self.audio_model = anet

    @torch.no_grad()
    def predict_image(self, image: Image.Image, top_k: int = 3) -> dict[str, Any]:
        if self.vision_model is None or self.vision_ckpt is None or self.vision_tf is None:
            raise RuntimeError("Unified vision checkpoint not found.")
        x = self.vision_tf(image.convert("RGB")).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.vision_model(x), dim=1)[0].cpu().numpy()
        names = self.vision_ckpt["class_names"]
        meta = self.vision_ckpt.get("species_meta", {})
        thr = float(self.vision_ckpt.get("open_set_threshold", 0.65))
        order = np.argsort(probs)[::-1][:top_k]
        top = []
        for idx in order:
            sci = names[int(idx)]
            sm = meta.get(sci, {})
            top.append({
                "scientific_name": sci,
                "common_name": sm.get("common_name", ""),
                "kingdom": sm.get("kingdom", ""),
                "category": sm.get("biological_category", ""),
                "confidence": round(float(probs[int(idx)]), 4),
            })
        top1_conf = top[0]["confidence"]
        entropy = float(-np.sum(probs * np.log(probs + 1e-9)))
        is_unknown = top1_conf < thr
        top_sci = top[0]["scientific_name"]
        return {
            "status": "UNKNOWN_OR_LOW_CONFIDENCE" if is_unknown else "KNOWN_SPECIES",
            "top1_confidence": top1_conf,
            "rejection_threshold": round(thr, 4),
            "predictive_entropy": round(entropy, 4),
            "predictions": top,
            "ecological_profile": self.profiles.get(top_sci, {}),
            "model_backbone": self.vision_ckpt["backbone"],
        }

    @torch.no_grad()
    def predict_audio(self, audio_path: Path, top_k: int = 3) -> dict[str, Any]:
        if self.audio_model is None or self.audio_ckpt is None:
            raise RuntimeError("Audio checkpoint not found.")
        wav = _decode_to_mono_wav_array(audio_path)
        spec = waveform_to_logmel(wav)
        x = torch.from_numpy(spec).unsqueeze(0).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.audio_model(x), dim=1)[0].cpu().numpy()
        names = self.audio_ckpt["class_names"]
        order = np.argsort(probs)[::-1][:top_k]
        top = [
            {
                "label": names[int(idx)],
                "confidence": round(float(probs[int(idx)]), 4),
                "is_environment": names[int(idx)] == "background_environment",
            }
            for idx in order
        ]
        top_lbl = top[0]["label"]
        return {
            "status": "ENVIRONMENT_BACKGROUND" if top_lbl == "background_environment" else ("LOW_CONFIDENCE" if top[0]["confidence"] < 0.40 else "DETECTED_SOUND"),
            "predictions": top,
            "ecological_profile": {} if top_lbl == "background_environment" else self.profiles.get(top_lbl, {}),
        }
