"""Phase 10D — Unified Multimodal Biodiversity Connector.

Single unified entry point routing Image, Text, and Audio inputs to:
  - Image -> BioCLIP2LogRegPredictor (C=100.0, frozen MSP threshold=0.931928, 52 classes)
             -> ImageV3Predictor (Image V3.1 v3.1.0) fallback
  - Text  -> TextV3Predictor (TF-IDF + taxonomy index) -> TextTaxonomicFallback
  - Audio -> AudioAdapter (AudioBackendProtocol slot for teammate's upgraded V3 audio model;
             does NOT claim legacy baseline as the teammate model)

Preserves all public signatures, backward compatibility with caller-injected predictors,
strict primary/fallback score separation, and fallback activation when primary is unavailable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from src.models.audio.audio_adapter import AudioAdapter, AudioBackendProtocol
from src.models.image.bioclip2_logreg_inference import BioCLIP2LogRegPredictor
from src.models.image.image_v3_inference import ImageV3Predictor
from src.models.multimodal.evidence_fusion import fuse_multimodal_evidence
from src.models.multimodal.modality_router import route_input
from src.models.multimodal.open_set_handler import resolve_open_set
from src.models.multimodal.output_schema import BiodiversityEvidence, sanitize_for_json
from src.models.pretrained.biodiversity_fallback import BiodiversityVisionFallback
from src.models.pretrained.text_fallback import TextTaxonomicFallback
from src.models.text.text_v3_inference import TextV3Predictor


class ImageV31FallbackAdapter:
    """Compatibility wrapper exposing ImageV3Predictor (3.1.0) as connector vision fallback."""

    def __init__(self, v31_predictor: ImageV3Predictor | None = None) -> None:
        self.v31 = v31_predictor or ImageV3Predictor()
        self.active_backend = "image_v3_1_efficientnet_b0" if self.v31.available else "none"

    def predict(self, image: Image.Image, top_k: int = 5) -> dict[str, Any]:
        res = self.v31.predict(image, top_k=top_k)
        if not res.get("ok"):
            return res
        res.setdefault("score_kind", "dual_score")
        res.setdefault("top_score", res.get("dual_score", 0.0))
        res.setdefault("warnings", ["Image V3.1 fallback scores use dual_score (MSP + centroid cosine), separate from primary BioCLIP 2 + LogReg MSP."])
        return res


class BaselineMultimodalConnector:
    def __init__(
        self,
        image_predictor: BioCLIP2LogRegPredictor | ImageV3Predictor | None = None,
        text_predictor: TextV3Predictor | None = None,
        audio_adapter: AudioAdapter | None = None,
        audio_backend: AudioBackendProtocol | None = None,
        vision_fallback: ImageV31FallbackAdapter | BiodiversityVisionFallback | Any | None = None,
        text_fallback: TextTaxonomicFallback | None = None,
    ) -> None:
        if image_predictor is not None:
            self.image_predictor = image_predictor
        else:
            self.image_predictor = BioCLIP2LogRegPredictor()

        if vision_fallback is not None:
            self.vision_fallback = vision_fallback
        elif isinstance(self.image_predictor, BioCLIP2LogRegPredictor):
            self.vision_fallback = ImageV31FallbackAdapter(v31_predictor=self.image_predictor.v31_fallback)
        else:
            self.vision_fallback = BiodiversityVisionFallback()

        self.text_predictor = text_predictor or TextV3Predictor()
        self.audio_adapter = audio_adapter or AudioAdapter(backend=audio_backend)
        self.text_fallback = text_fallback or TextTaxonomicFallback()

    def process_image(
        self,
        image_input: Image.Image | Path | str,
        *,
        context: dict[str, Any] | None = None,
    ) -> BiodiversityEvidence:
        try:
            img = image_input if isinstance(image_input, Image.Image) else Image.open(image_input)
        except Exception as exc:
            ctx = dict(context or {})
            return BiodiversityEvidence(
                input_modality="image",
                model_id=str(self.image_predictor.ckpt.get("model_id", "bioclip2_logreg_v3_2")),
                model_name=str(getattr(self.image_predictor, "model_name", "Frozen BioCLIP 2 + Class-Weighted LogReg (C=100.0)")),
                model_version=str(self.image_predictor.ckpt.get("version", "3.2.0-bioclip-lr")),
                predicted_scientific_name="",
                recognition_status="unknown",
                processing_status="error",
                uncertainty_reason=f"Image open failed: {exc}",
                explanation=f"Could not open image input: {exc}",
                warnings=[str(exc)],
                event_id=str(ctx.get("event_id") or ""),
                observation_id=str(ctx.get("observation_id") or ""),
                timestamp=str(ctx.get("timestamp") or ""),
                latitude=float(ctx["latitude"]) if ctx.get("latitude") is not None else None,
                longitude=float(ctx["longitude"]) if ctx.get("longitude") is not None else None,
                licence=str(ctx.get("licence") or ""),
                source_submodality=str(ctx.get("source_submodality") or ""),
                provenance=sanitize_for_json(dict(ctx.get("provenance") or {})),
            )

        if isinstance(self.image_predictor, BioCLIP2LogRegPredictor):
            primary = self.image_predictor.predict_primary_for_connector(img)
        else:
            primary = self.image_predictor.predict(img)

        min_cos = float(primary.get("min_candidate_cosine", 0.35))
        return resolve_open_set(
            modality="image",
            primary=primary,
            fallback_fn=lambda: self.vision_fallback.predict(img),
            min_candidate_score=min_cos,
            context=context,
        )

    def process_text(
        self,
        text_input: str,
        *,
        context: dict[str, Any] | None = None,
    ) -> BiodiversityEvidence:
        primary = self.text_predictor.predict(text_input)
        return resolve_open_set(
            modality="text",
            primary=primary,
            fallback_fn=lambda: self.text_fallback.predict(text_input),
            min_candidate_score=0.14,
            context=context,
        )

    def process_audio(
        self,
        audio_path: Path | str,
        *,
        context: dict[str, Any] | None = None,
    ) -> BiodiversityEvidence:
        primary = self.audio_adapter.predict(audio_path)
        return resolve_open_set(
            modality="audio",
            primary=primary,
            fallback_fn=None,  # No unapproved external audio foundation weights downloaded
            min_candidate_score=0.30,
            context=context,
        )

    def analyze(
        self,
        *,
        image: Image.Image | Path | str | None = None,
        text: str | None = None,
        audio: Path | str | None = None,
        auto_item: Any | None = None,
        explicit_modality: str | None = None,
        same_event_verified: bool = False,
        image_context: dict[str, Any] | None = None,
        text_context: dict[str, Any] | None = None,
        audio_context: dict[str, Any] | None = None,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        evidences: list[BiodiversityEvidence] = []
        base_ctx = dict(context or {})

        if auto_item is not None:
            routed = route_input(auto_item, explicit_modality=explicit_modality)
            if not routed["ok"]:
                evidences.append(BiodiversityEvidence(
                    input_modality="unknown",
                    model_id="modality_router",
                    model_name="Phase 10B Modality Router",
                    model_version="3.1.0",
                    predicted_scientific_name="",
                    recognition_status="unknown",
                    processing_status="error",
                    uncertainty_reason=routed["error"],
                    explanation=routed["error"],
                    warnings=[routed["error"]],
                    event_id=str(base_ctx.get("event_id") or ""),
                    observation_id=str(base_ctx.get("observation_id") or ""),
                ))
            elif routed["modality"] == "image":
                image = auto_item
                if routed.get("submodality"):
                    img_c = {**base_ctx, **(image_context or {}), "source_submodality": routed["submodality"]}
                    image_context = img_c
            elif routed["modality"] == "audio":
                audio = auto_item
            elif routed["modality"] == "text":
                text = auto_item

        if image is not None:
            evidences.append(self.process_image(image, context={**base_ctx, **(image_context or {})}))
        if text is not None:
            evidences.append(self.process_text(text, context={**base_ctx, **(text_context or {})}))
        if audio is not None:
            evidences.append(self.process_audio(audio, context={**base_ctx, **(audio_context or {})}))

        return fuse_multimodal_evidence(evidences, same_event_verified=same_event_verified)
