"""Phase 9B — Dedicated BioCLIP 2 (imageomics/bioclip-2, MIT) Inference Adapter.

Loads ONLY the verified local open_clip_model.safetensors + open_clip_config.json
from models/pretrained/bioclip2/ (zero surprise auto-downloads at inference time!).
Scores images zero-shot against an approved scientific-name candidate taxonomy list
loaded from frozen Dataset V3 metadata + Stage 2A catalogue (caching L2-norm float16
text embeddings on disk so VRAM/RAM stay tiny and latency stays fast!).

Strictly distinguishes cosine similarity scores from calibrated probabilities.
Never modifies primary Image V3 or historical checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BIOCLIP2_DIR = ROOT / "models" / "pretrained" / "bioclip2"
DEFAULT_TAXON_CSV = ROOT / "reports" / "dataset_v3_expansion" / "species_modality_counts.csv"
DEFAULT_CACHE_PT = DEFAULT_BIOCLIP2_DIR / "taxon_prompt_embeddings_v3.pt"
EXPECTED_SAFETENSORS_SHA256 = "b7b2bf6fbc95799e42630e394cf95803892ab447c1a8ab629dbc82fbeaf7dfef"


def _load_approved_taxon_candidates(csv_path: Path = DEFAULT_TAXON_CSV) -> list[dict[str, str]]:
    """Load real scientific names from V3 species_modality_counts.csv (excluding non-taxon keys)."""
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for _, r in df.iterrows():
        gk = r.get("gbif_taxon_key", "").strip()
        sci = r.get("scientific_name", "").strip()
        if not sci or sci.lower() in seen:
            continue
        # Exclude coarse non-species placeholders
        if gk.startswith(("lila_", "swg_", "ct_", "ext:")) or sci.lower() in {"empty", "unknown", "background_environment", "animal"}:
            continue
        seen.add(sci.lower())
        out.append({
            "gbif_taxon_key": gk,
            "scientific_name": sci,
            "common_name": r.get("common_name", "").strip(),
            "groups": r.get("all_group_tags", "").strip(),
        })
    return out


class BioCLIP2Adapter:
    model_id = "bioclip2_vit_l_14"
    version = "imageomics/bioclip-2@open_clip_model.safetensors"
    licence = "MIT"

    def __init__(
        self,
        model_dir: Path = DEFAULT_BIOCLIP2_DIR,
        device: str | None = None,
        taxon_csv: Path = DEFAULT_TAXON_CSV,
        min_similarity_threshold: float = 0.70,
        min_top_minus_mean: float = 0.09,
        min_score_std: float = 0.020,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.weights_path = self.model_dir / "open_clip_model.safetensors"
        self.config_path = self.model_dir / "open_clip_config.json"
        self.taxon_csv = Path(taxon_csv)
        self.min_similarity_threshold = min_similarity_threshold
        self.min_top_minus_mean = min_top_minus_mean
        self.min_score_std = min_score_std
        self.requested_device = device
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.available = False
        self.unavailable_reason = ""
        self.model = None
        self.preprocess = None
        self.tokenizer = None
        self.candidates_meta: list[dict[str, str]] = []
        self.text_embeds: torch.Tensor | None = None
        self.load_seconds: float = 0.0
        self._load()

    def _load(self) -> None:
        t0 = time.perf_counter()
        if not self.weights_path.exists() or not self.config_path.exists():
            self.unavailable_reason = f"BioCLIP 2 local weights missing under {self.model_dir}."
            return
        try:
            import open_clip
            from safetensors.torch import load_file
        except Exception as exc:
            self.unavailable_reason = f"open_clip/safetensors unavailable: {type(exc).__name__}: {exc}"
            return
        try:
            cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
            m_cfg = cfg.get("model_cfg") or {}
            pp_cfg = cfg.get("preprocess_cfg") or {}
            # Build exact ViT-L-14 architecture directly from official open_clip_config.json (offline, zero downloads!)
            model = open_clip.create_model(
                "ViT-L-14",
                pretrained=None,
                force_custom_text=bool(m_cfg.get("custom_text", False)),
                precision="fp16" if self.device.type == "cuda" else "fp32",
            )
            sd = load_file(str(self.weights_path), device="cpu")
            model.load_state_dict(sd, strict=True)
            model = model.to(self.device).eval()

            from torchvision import transforms
            mean = pp_cfg.get("mean") or [0.48145466, 0.4578275, 0.40821073]
            std = pp_cfg.get("std") or [0.26862954, 0.26130258, 0.27577711]
            sz = m_cfg.get("vision_cfg", {}).get("image_size", 224)
            preprocess = transforms.Compose([
                transforms.Resize(sz, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(sz),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])
            tokenizer = open_clip.get_tokenizer("ViT-L-14")

            self.model = model
            self.preprocess = preprocess
            self.tokenizer = tokenizer
            self.candidates_meta = _load_approved_taxon_candidates(self.taxon_csv)
            self._ensure_text_embeddings()
            self.available = True
            self.load_seconds = round(time.perf_counter() - t0, 2)
        except Exception as exc:
            self.unavailable_reason = f"BioCLIP 2 load failed: {type(exc).__name__}: {exc}"
            self.model = None
            self.available = False

    @torch.no_grad()
    def _ensure_text_embeddings(self) -> None:
        if not self.candidates_meta or self.model is None or self.tokenizer is None:
            return
        cache_p = self.model_dir / "taxon_prompt_embeddings_v3.pt"
        key_hash = hashlib.sha1(
            "\n".join(c["scientific_name"] for c in self.candidates_meta).encode("utf-8")
        ).hexdigest()
        if cache_p.exists():
            blob = torch.load(cache_p, map_location="cpu", weights_only=False)
            if blob.get("taxon_list_sha1") == key_hash and blob.get("embeds") is not None:
                self.text_embeds = blob["embeds"].to(self.device, dtype=torch.float16 if self.device.type == "cuda" else torch.float32)
                return

        prompts = [
            f"a photo of {c['scientific_name']}, {c['common_name']}" if c["common_name"] else f"a photo of {c['scientific_name']}"
            for c in self.candidates_meta
        ]
        feats = []
        bs = 64
        for i in range(0, len(prompts), bs):
            toks = self.tokenizer(prompts[i : i + bs]).to(self.device)
            with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                te = self.model.encode_text(toks)
                te = F.normalize(te.float(), p=2, dim=1)
            feats.append(te.cpu())
        all_t = torch.cat(feats, dim=0)
        torch.save({"taxon_list_sha1": key_hash, "count": len(prompts), "embeds": all_t.half()}, cache_p)
        self.text_embeds = all_t.to(self.device, dtype=torch.float16 if self.device.type == "cuda" else torch.float32)

    @torch.no_grad()
    def predict(self, image: Image.Image, top_k: int = 5) -> dict[str, Any]:
        if not self.available or self.model is None or self.preprocess is None or self.text_embeds is None:
            return {
                "ok": False,
                "model_id": self.model_id,
                "version": self.version,
                "bioclip2_available": False,
                "reason": self.unavailable_reason or "BioCLIP 2 adapter not initialized.",
                "candidates": [],
            }
        t0 = time.perf_counter()
        x = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        if self.device.type == "cuda":
            x = x.half()
        with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
            im_emb = self.model.encode_image(x)
            im_emb = F.normalize(im_emb.float(), p=2, dim=1)
            sims = (im_emb @ self.text_embeds.float().T)[0]
        sims_np = sims.cpu().numpy()
        order = np.argsort(sims_np)[::-1][:top_k]
        candidates = [
            {
                "gbif_taxon_key": self.candidates_meta[int(i)]["gbif_taxon_key"],
                "scientific_name": self.candidates_meta[int(i)]["scientific_name"],
                "common_name": self.candidates_meta[int(i)]["common_name"],
                "similarity": round(float(sims_np[int(i)]), 4),
            }
            for i in order
        ]
        top_sim = candidates[0]["similarity"] if candidates else 0.0
        s_mean = float(np.mean(sims_np))
        s_std = float(np.std(sims_np))
        top_minus_mean = top_sim - s_mean
        top_gap = (candidates[0]["similarity"] - candidates[1]["similarity"]) if len(candidates) >= 2 else 0.0
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        # Never emit `known` from pretrained zero-shot fallback — max `uncertain`!
        # Dispersion gate guards against OpenCLIP ViT-L/14 shifted cosine baseline on blank/noise images.
        has_signal = (
            top_sim >= self.min_similarity_threshold
            and top_minus_mean >= self.min_top_minus_mean
            and s_std >= self.min_score_std
        )
        status = "uncertain" if has_signal else "unknown"
        return {
            "ok": True,
            "model_id": self.model_id,
            "version": self.version,
            "licence": self.licence,
            "device": str(self.device),
            "bioclip2_available": True,
            "taxonomy_candidates_scored": len(self.candidates_meta),
            "latency_ms": latency_ms,
            "status": status,
            "top_score": round(top_sim, 4),
            "score_mean": round(s_mean, 4),
            "score_std": round(s_std, 4),
            "top_minus_mean": round(top_minus_mean, 4),
            "top1_top2_gap": round(top_gap, 4),
            "score_kind": "zero_shot_cosine_similarity",
            "candidates": candidates if has_signal else [],
            "warnings": [
                "BioCLIP 2 zero-shot cosine similarity is NOT a calibrated probability.",
                "Pretrained fallback predictions are tentative candidates only — NOT confirmed species identifications.",
            ] + ([] if has_signal else ["Flat/low cosine similarity across taxonomy (blank, noise, or non-biological subject) — no reliable candidate emitted."]),
        }
