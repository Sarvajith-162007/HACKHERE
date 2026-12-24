"""Phase 9A — Local Taxonomic Text Fallback Specialist (Zero Unapproved Downloads).

Checks if sentence_transformers / transformers are available (they are NOT installed).
Provides a transparent local genus/family/token-overlap fallback over taxonomy.csv and
vernacular_and_synonyms.csv — strictly labelled `local_taxonomic_fallback` (NEVER an LLM!).
"""

from __future__ import annotations

import csv
import importlib.util
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]


def _tokens(txt: str) -> set[str]:
    return {t for t in re.findall(r"[a-z]{3,}", (txt or "").lower()) if t not in {"the", "and", "for", "with", "that", "this", "from", "are", "found", "species"}}


class TextTaxonomicFallback:
    def __init__(self) -> None:
        self.transformers_installed = importlib.util.find_spec("transformers") is not None
        self.sentence_transformers_installed = importlib.util.find_spec("sentence_transformers") is not None
        self.entries: list[dict[str, Any]] = []
        tax_p = ROOT / "datasets" / "text" / "taxonomy.csv"
        if tax_p.exists():
            with tax_p.open("r", encoding="utf-8-sig", newline="") as fh:
                for r in csv.DictReader(fh):
                    sci = (r.get("scientific_name_shortlist") or "").strip()
                    if not sci:
                        continue
                    bag = " ".join(r.get(k, "") for k in ("scientific_name_shortlist", "kingdom", "phylum", "class_name", "order", "family", "genus"))
                    self.entries.append({
                        "scientific_name": sci,
                        "common_name": r.get("common_name", ""),
                        "genus": r.get("genus", "").lower(),
                        "family": r.get("family", "").lower(),
                        "order": r.get("order", "").lower(),
                        "tokens": _tokens(bag),
                    })

    def predict(self, text: str, top_k: int = 3) -> dict[str, Any]:
        qt = _tokens(text)
        if not qt or not self.entries:
            return {
                "ok": True, "model_id": "local_taxonomic_fallback",
                "pretrained_llm_available": False, "status": "unknown",
                "top_score": 0.0, "score_kind": "token_jaccard_similarity",
                "candidates": [], "warnings": ["No pretrained text/LLM backend installed; insufficient taxonomic tokens."],
            }
        scored = []
        for e in self.entries:
            inter = qt & e["tokens"]
            if not inter:
                continue
            jacc = len(inter) / float(len(qt | e["tokens"]))
            # Gentle bonus if exact genus matches
            if e["genus"] and e["genus"] in qt:
                jacc = min(1.0, jacc + 0.25)
            scored.append((jacc, e))
        scored.sort(key=lambda kv: -kv[0])
        cands = [
            {
                "scientific_name": e["scientific_name"],
                "common_name": e["common_name"],
                "similarity": round(float(sc), 4),
            }
            for sc, e in scored[:top_k]
            if sc >= 0.08
        ]
        top_s = cands[0]["similarity"] if cands else 0.0
        return {
            "ok": True,
            "model_id": "local_taxonomic_fallback",
            "pretrained_llm_available": False,
            "status": "uncertain" if top_s >= 0.25 else "unknown",
            "top_score": round(top_s, 4),
            "score_kind": "token_jaccard_similarity",
            "candidates": cands,
            "warnings": [
                "No pretrained sentence/LLM text model installed; used local taxonomic token/genus fallback only.",
                "Similarity is NOT a calibrated probability.",
            ],
        }
