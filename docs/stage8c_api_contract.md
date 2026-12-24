# Stage 8C Soundscape Audio Prediction API Contract

## 1. Endpoint Overview
- **Endpoint URL:** `/audio/soundscape/predict`
- **HTTP Method:** `POST`
- **Content-Type:** `multipart/form-data`
- **Non-blocking behavior:** Implemented as a synchronous FastAPI route (`def`), which FastAPI executes in its threadpool so inference does not block unrelated async endpoints (e.g., `/health`, `/overview`, `/observations`).

## 2. Request Fields (`multipart/form-data`)
| Field | Type | Required | Default | Allowed / Description |
|---|---|---|---|---|
| `file` | File (`UploadFile`) | Yes | — | Audio file (`.flac`, `.wav`, `.mp3`, `.ogg`, etc.), minimum duration `2.0 s`. |
| `model` | `string` | No | `"perch_v2"` | `"perch_v2"` (primary, 1,536-dim, `C=0.1`) or `"birdnet_v3"` (secondary, 1,280-dim, `C=1.0`). |
| `granularity` | `string` | No | `"segment"` | `"segment"` (returns per-5s-window predictions + recording summary) or `"recording"` (returns recording summary only, `segments: []`). |
| `observation_id` | `string` | No | `null` | Optional caller-supplied observation identifier echoed in response. |

### Example Request (`curl`)
```bash
curl -X POST "http://localhost:8000/audio/soundscape/predict" \
  -F "file=@sample_soundscape.flac" \
  -F "model=perch_v2" \
  -F "granularity=segment" \
  -F "observation_id=obs-wg-001"
```

### Example Request (`fetch`)
```javascript
const form = new FormData();
form.append("file", audioFile);
form.append("model", "perch_v2");
form.append("granularity", "segment");
const res = await fetch("/audio/soundscape/predict", { method: "POST", body: form });
const data = await res.json();
```

## 3. Example Successful Response (`200 OK`)
```json
{
  "model": "perch_v2",
  "backbone_version": "Perch v2 (pb, TF SavedModel)",
  "artifact_version": "stage8c-v1.0.0",
  "granularity": "segment",
  "recording_filename": "sample_soundscape.flac",
  "observation_id": "obs-wg-001",
  "sample_rate_hz": 32000,
  "duration_s": 10.0,
  "num_valid_segments": 2,
  "thresholds_used": {
    "segment": 0.5,
    "recording": 0.7
  },
  "segments": [
    {
      "segment_index": 0,
      "start_time_s": 0.0,
      "end_time_s": 5.0,
      "duration_s": 5.0,
      "predicted_species": [
        {
          "ebird_code": "rewbul",
          "common_name": "Red-whiskered Bulbul",
          "scientific_name": "Pycnonotus jocosus",
          "probability": 0.8412
        }
      ],
      "top_predictions": [
        {
          "ebird_code": "rewbul",
          "common_name": "Red-whiskered Bulbul",
          "scientific_name": "Pycnonotus jocosus",
          "probability": 0.8412
        }
      ],
      "probabilities": {
        "asfblu1": 0.0412,
        "rewbul": 0.8412
      }
    }
  ],
  "recording_predictions": {
    "aggregation": "max_pool_across_valid_segments",
    "predicted_species": [
      {
        "ebird_code": "rewbul",
        "common_name": "Red-whiskered Bulbul",
        "scientific_name": "Pycnonotus jocosus",
        "probability": 0.8412
      }
    ],
    "top_predictions": [],
    "probabilities": {
      "asfblu1": 0.0412,
      "rewbul": 0.8412
    }
  },
  "disclaimer": "Model-generated bioacoustic predictions are probabilistic screening evidence only; they do not confirm species presence or represent a new species discovery and require expert ecological verification."
}
```

## 4. Error Responses
- **`400 Bad Request`:** Invalid `model` or `granularity` parameter.
  ```json
  { "detail": "Unsupported model 'invalid_model'. Supported models: ['perch_v2', 'birdnet_v3']." }
  ```
- **`422 Unprocessable Entity`:** Empty file, audio shorter than `2.0 s`, or unreadable/corrupted audio.
  ```json
  { "detail": "Invalid audio input: Audio duration (0.50s) is shorter than minimum 2.0s window." }
  ```
- **`503 Service Unavailable`:** Missing serialized classifier artifacts in `models/audio/stage8/`.

## 5. Model Selection & Label Interpretation
- **Primary (`perch_v2`):** Native `5.0 s` windows at `32,000 Hz`, `1,536`-dim embeddings, `OneVsRestClassifier(LogisticRegression, C=0.1, class_weight="balanced")`. Segment threshold `0.50`, recording threshold `0.70`. Selected for stronger unseen-site generalization (`site_heldout`).
- **Secondary (`birdnet_v3`):** `5.0 s` input arrays processed internally as `3.0 s` sub-windows, mean-pooled and L2-normalized (`1,280`-dim), `OneVsRestClassifier(LogisticRegression, C=1.0, class_weight="balanced")`. Segment threshold `0.30`, recording threshold `0.70`.
- **Species labels:** Covers the `39` Western Ghats bird species (`ebird_code`) eligible under `site_heldout` evaluation. Probabilities are multilabel (independent per-species scores, not softmax summing to 1.0). Low probabilities or empty `predicted_species` must **never** be interpreted as a new species discovery.

## 6. Obtaining Pretrained Backbone Weights in Deployment
The serialized `.joblib` heads (`~416 KB` total) are stored in Git under `models/audio/stage8/`, whereas the large pretrained BirdNET 3.0 (`~300 MB`) and Perch v2 TensorFlow SavedModel weights are **not** committed to Git. On first inference call, the `birdnet` (`1.8.0`) Python package downloads and caches the pretrained backbones automatically:
- Set `APPDATA` (Windows) or `XDG_DATA_HOME` (Linux/macOS) and `KERAS_HOME` to a writable directory with sufficient disk space (`>= 1 GB`) before starting Uvicorn/FastAPI.
- Pre-warm both backbones at container/server startup via `load_audio_models(load_backbones=True)`.
