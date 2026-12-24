# Beyond the Canopy — Verified Biodiversity Model Setup & Release Guide

> **Release Scope:** Verified **Image** (`BioCLIP 2 + Logistic Regression` primary + `Image V3.1` fallback + `Image V3` rollback) and **Text** (`Text V3`) models, plus the hardened multimodal integration layer (`src/models/multimodal/`).  
> **Audio V3 Status:** **Pending teammate delivery.** `AudioAdapter` (`src/models/audio/audio_adapter.py`) provides `AudioBackendProtocol` so the teammate's newly trained Audio V3 model plugs in without changing the connector. The legacy `models/audio/final/audio_best.pt` baseline (`50%` test accuracy) is **NOT** Audio V3.

---

## 1. Published Model Artifacts & SHA-256 Checksums

| Model | Version / Config | Path | Size (Bytes) | SHA-256 |
|---|---|---|---:|---|
| **BioCLIP 2 + Class-Weighted LogReg** *(Primary Image)* | `bioclip2_logreg_v3_2` (`C=100.0`, `ood_method=msp`, `ood_threshold=0.931928`, `52` open-CC classes) | `models/image/v3_2_bioclip_lr/bioclip2_logreg_v3_2_prod.joblib` | 486,491 | `7ed6bda5e0cf06466f4148d6252262150d33305c2f40d82d73d914078208bb63` |
| **Image V3.1 (EfficientNet-B0)** *(Fallback Image)* | `image_v3_1_efficientnet_b0` (`3.1.0`, `52` classes, `dropout=0.4`) | `models/image/v3_1/efficientnet_b0_v3_1_best.pt` | 16,862,075 | `e69cc2cad5698a4b5c05a6c5ef1fe63f837e43ba697bd6e61b1e998bed0397e0` |
| **Image V3 (EfficientNet-B0)** *(Rollback Image)* | `image_v3_efficientnet_b0` (`3.0.0`, `52` classes) | `models/image/v3/efficientnet_b0_v3_best.pt` | 16,861,213 | `d552b4485eae88949f524ca707a93a0a07f90b35118732ab1cde87157805b4a5` |
| **Text V3 (TF-IDF Cosine + Exact Index)** | `text_v3_tfidf_cosine_retrieval` (`3.0.0`, `222` `CC-BY-SA-4.0` docs, `457` aliases) | `models/text/v3/text_v3_model.pkl` | 2,683,530 | `81a52ffaa2d70800e79d5e9d2197533e281529fcaa0e378684c07021c7ff25be` |
| **BioCLIP 2 Config** *(weights downloaded separately)* | `imageomics/bioclip-2` (`ViT-L-14`, `MIT`) | `models/pretrained/bioclip2/open_clip_config.json` | 534 | `1bf947e96e943fe50efd5c3e26c37f843a2fa3c358967719a68c8a6d17ce68c8` |

---

## 2. BioCLIP 2 Pretrained Weights Setup (~1.71 GB, Not Stored in Git)

The `1.71 GB` pretrained BioCLIP 2 weights (`open_clip_model.safetensors`) are **excluded from Git** and must be downloaded locally before running `BioCLIP2LogRegPredictor` or `BaselineMultimodalConnector`.

- **Official Repository:** `https://huggingface.co/imageomics/bioclip-2`
- **Licence:** `MIT`
- **Target Local Path:** `models/pretrained/bioclip2/open_clip_model.safetensors`
- **Expected Size:** `1,710,517,724` bytes
- **Expected SHA-256:** `b7b2bf6fbc95799e42630e394cf95803892ab447c1a8ab629dbc82fbeaf7dfef`

Download using `huggingface_hub` inside the project virtual environment:

```python
from huggingface_hub import hf_hub_download
import hashlib, pathlib

out = hf_hub_download(
    repo_id="imageomics/bioclip-2",
    filename="open_clip_model.safetensors",
    local_dir="models/pretrained/bioclip2",
)
sha = hashlib.sha256(pathlib.Path(out).read_bytes()).hexdigest()
assert sha == "b7b2bf6fbc95799e42630e394cf95803892ab447c1a8ab629dbc82fbeaf7dfef", f"Checksum mismatch: {sha}"
print("BioCLIP 2 weights verified:", out)
```

---

## 3. Required Dependencies

Install core dependencies from `requirements.txt` plus the model runtime packages in `.venv`:

- `torch>=2.4.0` (tested `2.11.0+cu128`), `torchvision>=0.19.0` (tested `0.26.0+cu128`)
- `open-clip-torch>=4.3.0` (`huggingface-hub>=2.8.0`, `safetensors>=0.8.0`, `timm>=1.0.32`)
- `scikit-learn>=1.4.0` (tested `1.8.0`), `joblib`, `scipy`
- `pandas>=2.1.0`, `numpy>=1.26.0`, `Pillow>=10.0.0`, `pytest>=8.0.0`

---

## 4. Preprocessing & Taxonomy Details

- **BioCLIP 2 + LogReg (`224×224`):** Bicubic resize to `224`, center crop `224`, RGB `[0,1]`, OpenCLIP mean `[0.48145466, 0.4578275, 0.40821073]` / std `[0.26862954, 0.26130258, 0.27577711]`, L2-normalized `768-D` image embedding → `LogisticRegression(C=100.0)` probabilities. Below frozen `MSP < 0.931928` returns **`unknown / needs expert review`** and invokes Image V3.1 fallback.
- **Image V3.1 (`224×224`):** Resize `256`, center crop `224`, ImageNet mean `[0.485, 0.456, 0.406]` / std `[0.229, 0.224, 0.225]`, `EfficientNet-B0` (`1280-D` L2-norm embeddings + train centroids, `dual_score` threshold `0.5842`).
- **Class Mapping & Taxonomy:** `52` open-CC (`CC0` / `CC-BY` / `CC-BY-SA`) species stored inside `class_keys` / `class_meta` of the `.joblib` and `.pt` checkpoints, paired with `datasets/text/taxonomy.csv` and `datasets/text/vernacular_and_synonyms.csv`.

---

## 5. Inference Usage Examples

### Unified Multimodal Connector (Recommended for Backend Integration)
```python
from src.models.multimodal.baseline_connector import BaselineMultimodalConnector

conn = BaselineMultimodalConnector()

# Image (auto-routed to BioCLIP 2 + LogReg primary, V3.1 fallback)
res_img = conn.analyze(auto_item="path/to/wildlife.jpg")

# Text (scientific name, common name, or ecological description)
res_txt = conn.analyze(text="Pavo cristatus")

# Camera-trap image with event provenance
res_cam = conn.analyze(
    auto_item="path/to/camtrap.jpg",
    explicit_modality="camera_trap",
    context={"event_id": "evt_001", "latitude": 11.41, "longitude": 76.70},
)
```

### Direct Image Predictor (with V3.1 Fallback)
```python
from PIL import Image
from src.models.image.bioclip2_logreg_inference import BioCLIP2LogRegPredictor

pred = BioCLIP2LogRegPredictor()
out = pred.predict(Image.open("path/to/wildlife.jpg"), top_k=3)
# out["status"] is "KNOWN_SPECIES" (>= 0.931928) or "unknown / needs expert review" (< 0.931928)
```

---

## 6. Evaluation Metrics & Known Limitations

| Model | Test Top-1 | Test Top-3 | Test Macro-F1 | Small-Class (`≤25`) Recall | OOD AUROC | Unknown TNR | False-Known Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BioCLIP 2 + LogReg (`C=100.0`, `msp ≥ 0.931928`)** *(not blind: inspected during V3.1 diagnosis)* | **98.56%** | **100.00%** | **98.28%** | **97.81%** | **0.9775** | **95.28%** | **4.72%** |
| **Image V3.1 (`EfficientNet-B0`, `v3.1.0`)** | 82.73% | 90.65% | 75.91% | 72.12% | 0.8486 | 89.98% | 10.02% |

- **Known Limitations:**
  - *Audio V3 pending:* `AudioAdapter` currently defaults to legacy `BaselineAudioBackend` (`50%` test accuracy) as a placeholder until the teammate's Audio V3 model is delivered.
  - *Text V3 scope:* Built on a 1-document-per-species `CC-BY-SA-4.0` Wikipedia corpus (`222` species); exact name lookup is deterministic, while description retrieval is a lightweight `TF-IDF` baseline rather than an independent multi-author classifier.
  - *Selective acceptance on `test`:* At frozen `msp ≥ 0.931928`, `90.17%` (`376/417`) of known test images are accepted as `known` with `99.73%` (`375/376`) accuracy (`89.93%` overall accepted-and-correct).
