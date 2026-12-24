"""Phase 10B — Hardened 4-Case Unknown Species & Closest-Candidate Handler.

Sequence:
  Case A: Trained model confidently recognizes a supported species -> `known`
  Case B: Trained model uncertain/unknown -> invoke modality fallback specialist
          (fallback candidates kept STRICTLY SEPARATE from primary candidates;
          preserves scientific_name, gbif_taxon_key, model_name, exact caution)
  Case C: Fallback unavailable/unreliable -> closest tentative candidate WITH exact caution:
          "MAYBE RELATED TO THIS SPECIES" (never converts unknown into confirmed known!)
  Case D: No reliable candidate exists -> `unknown` / insufficient evidence

Never mixes primary probabilities with fallback cosine similarities in one untagged list.
Never exposes internal NumPy embeddings inside evidence payloads.
"""

from __future__ import annotations

from typing import Any

from src.models.multimodal.output_schema import (
    MAYBE_RELATED_CAUTION,
    BiodiversityEvidence,
    normalize_candidate,
    sanitize_for_json,
)


def _extract_meta(context: dict[str, Any] | None) -> dict[str, Any]:
    ctx = context or {}
    return {
        "source_submodality": str(ctx.get("source_submodality") or ""),
        "event_id": str(ctx.get("event_id") or ""),
        "observation_id": str(ctx.get("observation_id") or ""),
        "timestamp": str(ctx.get("timestamp") or ""),
        "latitude": float(ctx["latitude"]) if ctx.get("latitude") is not None else None,
        "longitude": float(ctx["longitude"]) if ctx.get("longitude") is not None else None,
        "licence": str(ctx.get("licence") or ""),
        "provenance": sanitize_for_json(dict(ctx.get("provenance") or {})),
    }


def _infer_rank(cand: dict[str, Any]) -> str:
    r = str(cand.get("taxon_rank") or "").strip().lower()
    if r:
        return r
    sci = str(cand.get("scientific_name") or "").strip()
    if not sci or sci == "background_environment":
        return ""
    parts = sci.split()
    if len(parts) >= 2:
        return "species"
    return "higher_taxon"


def resolve_open_set(
    modality: str,
    primary: dict[str, Any],
    fallback_fn: Any | None = None,
    min_candidate_score: float = 0.25,
    context: dict[str, Any] | None = None,
) -> BiodiversityEvidence:
    meta_kwargs = _extract_meta(context)
    p_model_id = str(primary.get("model_id", "unknown"))
    p_model_name = str(primary.get("model_name") or p_model_id)
    p_version = str(primary.get("version", "0.0.0"))
    raw_p_clean = sanitize_for_json(primary)

    if not primary.get("ok"):
        err_msg = str(primary.get("error", "primary_model_failed"))
        fb_res: dict[str, Any] = {}
        if fallback_fn is not None:
            try:
                fb_res = fallback_fn() or {}
            except Exception as exc:
                fb_res = {"ok": False, "error": str(exc), "candidates": []}

        if fb_res.get("ok"):
            raw_fb_clean = sanitize_for_json(fb_res)
            fb_model_id = str(fb_res.get("model_id", ""))
            fb_kind = str(fb_res.get("score_kind", "dual_score" if "dual_score" in fb_res else "fallback_similarity"))
            fb_warnings = list(fb_res.get("warnings") or [])
            norm_fb_cands = [
                normalize_candidate(c, source_model=fb_model_id or "fallback", source_role="fallback", score_kind=fb_kind)
                for c in (fb_res.get("candidates") or [])
                if isinstance(c, dict)
            ]
            fb_top = norm_fb_cands[0] if norm_fb_cands else {}
            fb_score = round(float(fb_res.get("top_score", fb_res.get("dual_score", fb_top.get("score", 0.0)))), 4)
            return BiodiversityEvidence(
                input_modality=modality,
                model_id=p_model_id,
                model_name=p_model_name,
                model_version=p_version,
                predicted_scientific_name=fb_top.get("scientific_name", ""),
                common_name=fb_top.get("common_name", ""),
                gbif_taxon_key=fb_top.get("gbif_taxon_key", ""),
                taxon_rank=_infer_rank(fb_top) if fb_top else "",
                candidates=norm_fb_cands,
                primary_candidates=[],
                fallback_candidates=norm_fb_cands,
                score=fb_score,
                score_kind=fb_kind,
                recognition_status="uncertain",
                evidence_source="fallback",
                fallback_used=True,
                fallback_model_id=fb_model_id,
                caution_message=MAYBE_RELATED_CAUTION,
                uncertainty_reason=f"Primary model unavailable ({err_msg}); fallback {fb_model_id} used.",
                explanation=(
                    f"Primary {p_model_name} unavailable ({err_msg}). "
                    f"Fallback {fb_model_id} used ({fb_kind}={fb_score:.4f}); marked uncertain."
                ),
                warnings=[err_msg, "PRIMARY_MODEL_UNAVAILABLE_FALLBACK_USED"] + fb_warnings,
                raw_primary=raw_p_clean,
                raw_fallback=raw_fb_clean,
                **meta_kwargs,
            )

        fb_err = str(fb_res.get("error", "")) if isinstance(fb_res, dict) and fb_res else ""
        warns = [err_msg] + ([f"Fallback also failed: {fb_err}"] if fb_err else [])
        return BiodiversityEvidence(
            input_modality=modality,
            model_id=p_model_id,
            model_name=p_model_name,
            model_version=p_version,
            predicted_scientific_name="",
            recognition_status="unknown",
            processing_status="error",
            uncertainty_reason=err_msg,
            explanation=f"Primary {modality} model failed ({err_msg})" + (f" and fallback failed ({fb_err})." if fb_err else "."),
            warnings=warns,
            raw_primary=raw_p_clean,
            raw_fallback=sanitize_for_json(fb_res) if isinstance(fb_res, dict) else {},
            **meta_kwargs,
        )

    p_status = str(primary.get("status", "unknown"))
    p_score = round(float(primary.get("dual_score", primary.get("top_score", primary.get("top_probability", 0.0)))), 4)
    p_kind = str(primary.get("score_kind", "dual_score" if "dual_score" in primary else "probability"))
    p_warnings = list(primary.get("warnings") or [])
    ev_src = "mock" if primary.get("is_mock") else ("adapter" if modality == "audio" else "primary_trained")

    # Normalize primary candidates with explicit source provenance (never mixed with fallback!)
    norm_primary_cands = [
        normalize_candidate(c, source_model=p_model_id, source_role="primary", score_kind=p_kind)
        for c in (primary.get("candidates") or [])
        if isinstance(c, dict)
    ]
    p_top = norm_primary_cands[0] if norm_primary_cands else {}

    # Environment background pass-through for audio
    if p_status == "environment_background":
        return BiodiversityEvidence(
            input_modality=modality,
            model_id=p_model_id,
            model_name=p_model_name,
            model_version=p_version,
            predicted_scientific_name="background_environment",
            gbif_taxon_key="",
            taxon_rank="",
            candidates=norm_primary_cands,
            primary_candidates=norm_primary_cands,
            fallback_candidates=[],
            score=p_score,
            score_kind=p_kind,
            recognition_status="environment_background",
            evidence_source=ev_src,
            explanation=f"Audio classified as non-target environmental background ({p_kind}={p_score:.4f}).",
            warnings=p_warnings,
            raw_primary=raw_p_clean,
            **meta_kwargs,
        )

    # Case A: Confident trained-model recognition!
    if p_status == "known" and p_top:
        return BiodiversityEvidence(
            input_modality=modality,
            model_id=p_model_id,
            model_name=p_model_name,
            model_version=p_version,
            predicted_scientific_name=p_top["scientific_name"],
            common_name=p_top["common_name"],
            gbif_taxon_key=p_top["gbif_taxon_key"],
            taxon_rank=_infer_rank(p_top),
            candidates=norm_primary_cands,
            primary_candidates=norm_primary_cands,
            fallback_candidates=[],
            score=p_score,
            score_kind=p_kind,
            recognition_status="known",
            evidence_source=ev_src,
            explanation=f"Primary model {p_model_name} ({p_version}) recognized {p_top['scientific_name']} ({p_kind}={p_score:.4f}).",
            warnings=p_warnings,
            raw_primary=raw_p_clean,
            **meta_kwargs,
        )

    # Case B: Invoke pretrained/secondary fallback specialist!
    fb_res: dict[str, Any] = {}
    if fallback_fn is not None:
        try:
            fb_res = fallback_fn() or {}
        except Exception as exc:
            fb_res = {"ok": False, "error": str(exc), "candidates": []}

    raw_fb_clean = sanitize_for_json(fb_res)
    fb_used = bool(fb_res.get("ok"))
    fb_model_id = str(fb_res.get("model_id", "")) if fb_used else ""
    fb_kind = str(fb_res.get("score_kind", "dual_score" if "dual_score" in fb_res else "fallback_similarity")) if fb_used else ""
    fb_status = str(fb_res.get("status", "unknown")) if fb_used else "unknown"
    fb_warnings = list(fb_res.get("warnings") or [])
    norm_fb_cands = [
        normalize_candidate(c, source_model=fb_model_id or "fallback", source_role="fallback", score_kind=fb_kind or "fallback_similarity")
        for c in (fb_res.get("candidates") or [])
        if isinstance(c, dict)
    ] if fb_used else []
    fb_top = norm_fb_cands[0] if norm_fb_cands else {}
    fb_score = round(float(fb_res.get("top_score", fb_res.get("dual_score", fb_top.get("score", 0.0)))), 4) if fb_used else 0.0

    # Never let fallback silently emit `known` ground truth — max `uncertain` with explicit provenance!
    # Also NEVER mix fallback similarity entries and primary probability entries in the same `candidates` list!
    if fb_used and fb_top and fb_status in ("known", "uncertain") and fb_score >= max(min_candidate_score, 0.25):
        return BiodiversityEvidence(
            input_modality=modality,
            model_id=p_model_id,
            model_name=p_model_name,
            model_version=p_version,
            predicted_scientific_name=fb_top["scientific_name"],
            common_name=fb_top["common_name"],
            gbif_taxon_key=fb_top["gbif_taxon_key"],
            taxon_rank=_infer_rank(fb_top),
            candidates=norm_fb_cands,  # Strictly fallback score family ONLY
            primary_candidates=norm_primary_cands,  # Primary scores preserved separately!
            fallback_candidates=norm_fb_cands,
            score=fb_score,
            score_kind=fb_kind or "fallback_similarity",
            recognition_status="uncertain",
            evidence_source="fallback",
            fallback_used=True,
            fallback_model_id=fb_model_id,
            caution_message=MAYBE_RELATED_CAUTION,
            uncertainty_reason=f"Primary model uncertain/unsupported ({p_status}, {p_kind}={p_score:.4f}); tentative candidate proposed by {fb_model_id} ({fb_kind}={fb_score:.4f}).",
            explanation=(
                f"Primary {p_model_name} returned {p_status} ({p_kind}={p_score:.4f}). "
                f"Fallback {fb_model_id} suggested tentative candidate {fb_top['scientific_name']} "
                f"({fb_kind}={fb_score:.4f}); scores are kept strictly separate and NOT confirmed."
            ),
            warnings=p_warnings + fb_warnings + ["Fallback output is NOT a confirmed known-species identification; primary and fallback scores are kept separate."],
            raw_primary=raw_p_clean,
            raw_fallback=raw_fb_clean,
            **meta_kwargs,
        )

    # Case C: Closest tentative candidate from primary embedding / similarity if above floor!
    emb_raw = list(primary.get("nearest_embedding_candidates") or primary.get("candidates") or [])
    if emb_raw:
        top_raw = emb_raw[0]
        c_kind = "cosine_similarity" if "similarity" in top_raw else p_kind
        norm_emb_cands = [
            normalize_candidate(c, source_model=p_model_id, source_role="primary", score_kind="cosine_similarity" if "similarity" in c else p_kind)
            for c in emb_raw[:3]
            if isinstance(c, dict)
        ]
        top_c = norm_emb_cands[0] if norm_emb_cands else {}
        cs = float(top_c.get("score", 0.0))
        if cs >= min_candidate_score and top_c.get("scientific_name"):
            return BiodiversityEvidence(
                input_modality=modality,
                model_id=p_model_id,
                model_name=p_model_name,
                model_version=p_version,
                predicted_scientific_name="",  # DO NOT convert unknown into confirmed prediction!
                common_name="",
                gbif_taxon_key="",  # Confirmed taxon ID withheld; preserved in candidates[0]["gbif_taxon_key"]!
                taxon_rank="",
                candidates=norm_emb_cands,
                primary_candidates=norm_primary_cands,
                fallback_candidates=norm_fb_cands,
                score=round(cs, 4),
                score_kind=c_kind,
                recognition_status="unknown",
                evidence_source="reconciled" if fb_used else ev_src,
                fallback_used=fb_used,
                fallback_model_id=fb_model_id,
                caution_message=MAYBE_RELATED_CAUTION,
                uncertainty_reason=f"Observation outside confident trained range ({p_status}, primary {p_kind}={p_score:.4f}); closest tentative candidate preserved for investigation only.",
                explanation=(
                    f"No confirmed species matched. Closest primary candidate is {top_c['scientific_name']} "
                    f"({c_kind}={cs:.4f}); retained as unknown with investigation caution."
                ),
                warnings=p_warnings + fb_warnings + ["Similarity score is NOT a calibrated probability; do not treat as confirmed species ID."],
                raw_primary=raw_p_clean,
                raw_fallback=raw_fb_clean,
                **meta_kwargs,
            )

    # Case D: Pure unknown / insufficient evidence (do NOT fabricate a closest species!)
    return BiodiversityEvidence(
        input_modality=modality,
        model_id=p_model_id,
        model_name=p_model_name,
        model_version=p_version,
        predicted_scientific_name="",
        gbif_taxon_key="",
        taxon_rank="",
        candidates=[],
        primary_candidates=norm_primary_cands,
        fallback_candidates=norm_fb_cands,
        score=p_score,
        score_kind=p_kind,
        recognition_status="unknown",
        evidence_source="reconciled" if fb_used else ev_src,
        fallback_used=fb_used,
        fallback_model_id=fb_model_id,
        caution_message="",
        uncertainty_reason="No reliable supported species or close candidate met minimum similarity/confidence threshold.",
        explanation="Insufficient biological evidence to propose a species or close candidate.",
        warnings=p_warnings + fb_warnings + ["Insufficient evidence for species identification."],
        raw_primary=raw_p_clean,
        raw_fallback=raw_fb_clean,
        **meta_kwargs,
    )
