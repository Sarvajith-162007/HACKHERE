"""FastAPI backend for Stage 4 Biodiversity Investigation Dashboard."""

from __future__ import annotations

from functools import lru_cache
import shutil
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile

from app.backend.data_service import InvestigationDataService
from app.backend.explanation_assistant import build_grounded_explanation
from src.inference.stage8_audio_predictor import (
    SUPPORTED_GRANULARITIES,
    SUPPORTED_MODELS,
    predict_soundscape,
)

app = FastAPI(
    title="Beyond the Canopy — Biodiversity Investigation API",
    version="0.4.0",
    description="Read-only API serving Stage 3 quality-gated novelty, cluster, and ecological evidence.",
)


@lru_cache(maxsize=1)
def get_service() -> InvestigationDataService:
    return InvestigationDataService()


@app.get("/health")
def health() -> dict[str, Any]:
    svc = get_service()
    return {"status": "ok", "observations_loaded": len(svc.observations)}


@app.get("/overview")
def overview() -> dict[str, Any]:
    return get_service().get_overview()


@app.get("/observations")
def list_observations(
    modality: str | None = Query(default=None),
    triage_state: str | None = Query(default=None),
    species_id: str | None = Query(default=None),
    cluster_id: int | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    return get_service().list_observations(
        modality=modality,
        triage_state=triage_state,
        species_id=species_id,
        cluster_id=cluster_id,
        limit=limit,
        offset=offset,
    )


@app.get("/observations/{observation_id}")
def get_observation(observation_id: str) -> dict[str, Any]:
    detail = get_service().get_observation_detail(observation_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Observation '{observation_id}' not found.")
    return detail


@app.get("/observations/{observation_id}/ecology")
def get_observation_ecology(observation_id: str) -> dict[str, Any]:
    eco = get_service().get_ecological_evidence(observation_id)
    if eco is None:
        raise HTTPException(status_code=404, detail=f"Observation '{observation_id}' not found.")
    return eco


@app.get("/observations/{observation_id}/explain")
def explain_observation(observation_id: str) -> dict[str, Any]:
    svc = get_service()
    obs = svc.obs_by_id.get(observation_id)
    if obs is None:
        raise HTTPException(status_code=404, detail=f"Observation '{observation_id}' not found.")
    eco = svc.get_ecological_evidence(observation_id) or {}
    return build_grounded_explanation(obs, eco, svc.species_profiles)


@app.get("/clusters")
def list_clusters(modality: str | None = Query(default=None)) -> list[dict[str, Any]]:
    return get_service().list_clusters(modality=modality)


@app.get("/audio/comparison")
def audio_model_comparison() -> dict[str, Any]:
    import json

    svc = get_service()
    comp_path = svc.pm.reports_dir / "stage5_audio_model_comparison.json"
    if not comp_path.exists():
        raise HTTPException(status_code=404, detail="Stage 5 audio model comparison report not generated yet.")
    return json.loads(comp_path.read_text(encoding="utf-8"))


@app.get("/multimodal/paired")
def list_paired_multimodal() -> dict[str, Any]:
    items = get_service().list_paired_multimodal()
    return {"total": len(items), "items": items}


@app.get("/multimodal/paired/{obs_id}")
def get_paired_multimodal(obs_id: str) -> dict[str, Any]:
    for item in get_service().list_paired_multimodal():
        if item["shared_inat_observation_id"] == obs_id:
            return item
    raise HTTPException(status_code=404, detail=f"Paired observation '{obs_id}' not found.")


@app.post("/audio/soundscape/predict")
def predict_audio_soundscape(
    file: UploadFile = File(...),
    model: str = Form(default="perch_v2"),
    granularity: str = Form(default="segment"),
    observation_id: str | None = Form(default=None),
) -> dict[str, Any]:
    """Run Stage 8C soundscape species screening on an uploaded audio file."""
    if model not in SUPPORTED_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported model '{model}'. Supported models: {list(SUPPORTED_MODELS)}.",
        )
    if granularity not in SUPPORTED_GRANULARITIES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported granularity '{granularity}'. Supported: {list(SUPPORTED_GRANULARITIES)}.",
        )
    orig_name = file.filename or "upload.wav"
    suffix = Path(orig_name).suffix or ".wav"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = Path(tmp.name)
        if tmp_path.stat().st_size == 0:
            raise HTTPException(status_code=422, detail="Uploaded audio file is empty.")
        result = predict_soundscape(
            tmp_path,
            model=model,
            granularity=granularity,
            observation_id=observation_id,
        )
        result["recording_filename"] = orig_name
        return result
    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid audio input: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Audio decoding or inference failed: {exc}") from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
