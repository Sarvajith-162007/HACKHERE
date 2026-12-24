"""Phase 9A — Inference wrapper for Versioned Dataset V3 Text Model."""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np

from src.models.text.text_v3_model import OUT_MODEL_DIR, _norm

DEFAULT_TEXT_MODEL = OUT_MODEL_DIR / "text_v3_model.pkl"


class TextV3Predictor:
    def __init__(self, model_path: Path = DEFAULT_TEXT_MODEL) -> None:
        self.model_path = model_path
        self.available = False
        self.art: dict[str, Any] = {}
        if model_path.exists():
            with model_path.open("rb") as fh:
                self.art = pickle.load(fh)
            self.available = True

    def predict(self, text: str, top_k: int = 5) -> dict[str, Any]:
        if not self.available:
            return {"ok": False, "error": f"Text V3 model unavailable at {self.model_path}"}
        q_raw = (text or "").strip()
        q_norm = _norm(q_raw)
        if not q_norm or len(q_norm) < 2:
            return {
                "ok": True, "model_id": self.art["model_id"], "version": self.art["version"],
                "query_type": "empty_or_too_short", "status": "unknown", "top_score": 0.0,
                "score_kind": "similarity", "candidates": [], "warnings": ["Input text too short for reliable matching."],
            }

        docs = self.art["docs"]
        name_idx = self.art["name_index"]
        # 1. Exact scientific name / common name / synonym match
        if q_norm in name_idx:
            di = name_idx[q_norm]
            d = docs[di]
            return {
                "ok": True, "model_id": self.art["model_id"], "version": self.art["version"],
                "query_type": "exact_taxon_lookup", "status": "known", "top_score": 1.0,
                "score_kind": "exact_match",
                "candidates": [{
                    "gbif_taxon_key": d["gbif_taxon_key"],
                    "scientific_name": d["scientific_name"],
                    "common_name": d["common_name"],
                    "group": d["group"],
                    "similarity": 1.0,
                    "taxonomy": d["taxonomy"],
                }],
                "warnings": [],
            }

        # 2. Check if a known binomial name appears verbatim inside a longer query!
        q_type = "scientific_name_candidate" if re.fullmatch(r"[A-Z][a-z]+\s+[a-z]+", q_raw) else "description_or_free_text"
        vec = self.art["vectorizer"]
        mat = self.art["matrix"]
        qv = vec.transform([q_norm])
        qn = float(np.sqrt(qv.multiply(qv).sum())) + 1e-12
        sims = np.asarray((mat @ (qv / qn).T).todense()).ravel()
        order = np.argsort(sims)[::-1][:top_k]
        top_sim = float(sims[order[0]]) if len(order) else 0.0
        candidates = [
            {
                "gbif_taxon_key": docs[int(i)]["gbif_taxon_key"],
                "scientific_name": docs[int(i)]["scientific_name"],
                "common_name": docs[int(i)]["common_name"],
                "group": docs[int(i)]["group"],
                "similarity": round(float(sims[int(i)]), 4),
                "taxonomy": docs[int(i)]["taxonomy"],
            }
            for i in order
            if float(sims[int(i)]) > 0.02
        ]
        k_thr = float(self.art["known_threshold"])
        u_thr = float(self.art["uncertain_threshold"])
        # Note: a binomial NOT in name_index is likely an unsupported species, even with high char-overlap!
        if q_type == "scientific_name_candidate":
            status = "unknown" if top_sim < 0.85 else "uncertain"
        elif top_sim >= k_thr:
            status = "known"
        elif top_sim >= u_thr:
            status = "uncertain"
        else:
            status = "unknown"
        return {
            "ok": True, "model_id": self.art["model_id"], "version": self.art["version"],
            "query_type": q_type, "status": status, "top_score": round(top_sim, 4),
            "score_kind": "cosine_similarity",
            "known_threshold": k_thr, "uncertain_threshold": u_thr,
            "candidates": candidates,
            "warnings": (
                ["Similarity score is NOT a calibrated probability."]
                + (["Scientific name not present in supported 222-species reference index."] if q_type == "scientific_name_candidate" else [])
            ),
        }
