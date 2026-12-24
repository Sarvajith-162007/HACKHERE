# Investigation Dashboard & API Guide (Stage 4)

## Setup

Use the project-local virtual environment on `D:`:

```powershell
# Start the FastAPI backend (optional standalone API)
D:\OotyHacks\HACKHERE\.venv\Scripts\uvicorn.exe app.backend.api:app --host 127.0.0.1 --port 8000

# Start the Streamlit Investigation Dashboard
D:\OotyHacks\HACKHERE\.venv\Scripts\streamlit.exe run app/frontend/dashboard.py --server.port 8501
```

## API Endpoints

- `GET /health` — service status and loaded observation count.
- `GET /overview` — modality counts, triage distribution, cluster/noise stats, species coverage, and scientific notice.
- `GET /observations` — filterable by `modality`, `triage_state`, `species_id`, `cluster_id`, `limit`, `offset`.
- `GET /observations/{observation_id}` — full observation metadata, quality indicators, novelty scores, BirdNET segments (audio), and ecological evidence.
- `GET /observations/{observation_id}/ecology` — direct observation metadata vs. `observation_level` / `species_level` ecological context.
- `GET /observations/{observation_id}/explain` — evidence-grounded explanation with citations.
- `GET /clusters` — HDBSCAN cluster summaries per modality.

## Scientific Safeguards

- Flagged `potentially_unfamiliar_biological` observations are **investigation candidates**, never confirmed new species.
- Audio `frame_rms_dynamic_range_db` (90th vs. 10th percentile 50ms frame RMS) is an **uncalibrated dynamic-range proxy**, not a calibrated SNR.
- GloBI biotic interaction records are **species-level** (`evidence_scope: "species_level"`), not direct site-level observations.
- Visual (`384-dim` DINOv2) and audio (`1280-dim` BirdNET 3.0) pipelines remain strictly independent.
