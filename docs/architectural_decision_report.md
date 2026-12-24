# Architectural Decision Report — OotyHacks 2026 (HACKHERE)

**Project:** Beyond the Canopy: Multimodal AI for Biodiversity Discovery & Unknown Species Recognition  
**Repository:** `OotyHacks/HACKHERE/`  
**Date:** 2026-12-22  
**Audit Mode:** Strictly read-only inspection (no code modified, no packages installed, no data downloaded or deleted).

---

## Epistemic Labeling Convention

Throughout this report, statements are explicitly tagged to distinguish evidence from judgment:
- **[VERIFIED]** — Directly observed in repository files, manifests, data audits, or command output during this session.
- **[INFERRED]** — Logical engineering or scientific conclusion derived from verified facts.
- **[RECOMMENDED]** — Architectural or implementation decision proposed for team approval.
- **[UNESTABLISHED]** — Could not be verified without running additional tools, accessing gated APIs, or inspecting un-downloaded archives.

---

## 1. Executive Summary

**[VERIFIED]** The `HACKHERE` repository is far ahead of its `README.md` ("Phase 1"): Phases 1 through 5H and 5J are implemented in `src/dataset/`, producing a strictly licence-audited (`CC0`, `CC-BY`, `CC-BY-SA`, plus documented EU Open Data / U.S. Gov Public Domain) multimodal corpus of **4,245 general biodiversity images** (22 target species), **106 unique animal audio recordings** (9/18 animal species, plus 106 derived 1:1 MP3s and 3 environmental clips), **100 Spain camera-trap images** (single deployment, European fauna), **1,650 India/Western Ghats camera-trap metadata rows** (0 JPEGs), **25 species text profiles**, **14 ecological/tabular datasets** (including 3,872 GloBI interactions), and **13 GeoTIFFs + 1,040 climate rows**. However, `src/training/`, `src/evaluation/`, and `datasets/splits/*.csv` remain unimplemented placeholders.

**[VERIFIED]** Two critical hardware and data realities govern every architectural decision:
1. **Near-zero cross-modal pairing:** Only **1** observation (`iNaturalist 148511144`, *Duttaphrynus melanostictus*) pairs an image and an audio recording across all 4,245 images and 106 audio clips.
2. **Local GPU constraint:** The active machine has an **NVIDIA GeForce RTX 2050 with 4 GB VRAM** (not the `RTX 5050` / `8 GB` assumed in `configs/training_config.yaml`), and currently has **CPU-only PyTorch (`2.14.1+cpu`)** installed.

### Summary of the Four Architectural Decisions

| Decision | Recommended Choice | Confidence | Primary Justification |
| :--- | :--- | :---: | :--- |
| **1. Architecture Spectrum** | **Spectrum C: Multimodal** (Visual-anchored + modular Audio + Ecological Metadata, independent pipelines) | **High** | Visual covers 22/22 species (4,245 images); Audio covers 9/18 animal species (106 clips); rich WG ecological/geospatial context is already curated. |
| **2. Models** | **Pretrained Foundation Baselines**: **DINOv2** (vision embeddings + linear/prototype head), **BirdNET / Perch** (audio embeddings), **MegaDetector V6** (camera-trap pre-filter only) | **High** | 106 audio clips and ~190 images/species cannot support training large models from scratch; frozen foundation embeddings fit 4 GB VRAM (or CPU). |
| **3. Multimodal Fusion** | **Late Fusion (Option 1)**: Independent modality inference + metadata/spatiotemporal evidence correlation | **Very High** | Only **1** paired audio-image observation exists; 13/22 species lack audio; trainable cross-attention/intermediate fusion has no paired training signal. |
| **4. Novelty Detection** | **Quality-Gated Embedding Distance + HDBSCAN Clustering** (Prototype cosine + Mahalanobis/Energy + HDBSCAN on unfamiliar residuals) | **High** | No labelled "unknown species" set exists; quality gating prevents noisy/short/blank inputs from being misclassified as novel species. |

---

## 2. Existing Repository Implementation Audit

### 2.1 Documentation & Configuration Status
- **[VERIFIED]** `README.md` and `docs/architecture.md` describe only Phase 1 ("No datasets have been downloaded and no model training has started"), which is **stale** relative to `docs/development_log.md` and `datasets/`.
- **[VERIFIED]** `configs/dataset_config.yaml` enforces safety defaults (`allow_downloads: false`, `dry_run: true`, `70/15/15` grouped split ratios, `min_images_per_species_for_split: 10`).
- **[VERIFIED]** `configs/animal_config.yaml` and `configs/plant_config.yaml` remain template files with all `enabled: false`.
- **[VERIFIED]** `configs/training_config.yaml` is marked `status: "placeholder_not_active"` and specifies `gpu: "NVIDIA RTX 5050"`, `vram_gb: 8`, `system_ram_gb: 16`, `os: "Windows 11"`.

### 2.2 Source Code & Tests
- **[VERIFIED]** `src/dataset/` contains **27 Python modules** covering Phases 1–5J: metadata discovery, licence/attribution enforcement, selective image/audio/text acquisition, VLC-based MP3 conversion + PCM decode verification (`phase3d_mp3_conversion.py`), field-recording ingest (`phase3e_field_recording_ingest.py`), ecology/geospatial COG clipping (`phase5e_cog_clipping.py`), camera-trap ingest (`phase5f_camera_trap_ingest.py`, `phase5h_wildintel_acquisition.py`), and read-only audit (`phase5j_readiness_audit.py`).
- **[VERIFIED]** `src/preprocessing/` implements `image_validator.py`, `duplicate_detector.py`, `label_cleaner.py`, `dataset_splitter.py` (leakage-resistant grouped splitting), and `image_resizer.py`.
- **[VERIFIED]** `src/training/animal_training.py`, `src/training/plant_training.py`, `src/evaluation/classification_metrics.py`, and `src/evaluation/evaluation_report.py` are **1-line placeholder docstrings** (`NOT IMPLEMENTED in Phase 1`).
- **[VERIFIED]** `datasets/splits/{animals,plants}_{train,validation,test}.csv` are **162-byte empty header templates**; grouped splitting has not yet been executed.
- **[VERIFIED]** `tests/` contains **22 test files**. Running `pytest -q --ignore=tests/test_phase5j_readiness_audit.py` yields **`77 passed, 1 deselected`** (network tests excluded by `pytest.ini`). `tests/test_phase5j_readiness_audit.py` fails collection with `ModuleNotFoundError: No module named 'rasterio'` because `.venv` referenced in `development_log.md` is not present in the workspace.

---

## 3. Dataset Statistics and Quality Assessment

**[VERIFIED]** All counts below are verified against `datasets/phase5j/phase5j_data_quality_report.json`, `datasets/phase5j/phase5j_master_dataset_inventory.csv`, and direct manifest/CSV checks:

| Collection / Modality | Phase | Disk Files | Independent Units | Derived Units | Storage (MB) | Readiness |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| General Biodiversity Images (22 spp) | 3 | 4,245 | 4,245 | 0 | 2,372.31 | `READY WITH LIMITATIONS` |
| Camera-Trap Images — India/WG | 5F | 0 | 0 | 0 | 0.00 | `BLOCKED` (0 JPEGs) |
| Camera-Trap Metadata — Poomale (India/WG) | 5F | 7 | 1,650 rows | 0 | 1.23 | `READY WITH LIMITATIONS` |
| Camera-Trap Images — WildINTEL (Spain) | 5H | 100 | 100 | 0 | 45.21 | `READY WITH LIMITATIONS` |
| Animal Audio — Originals (9/18 spp) | 3/3B/3C | 106 | 106 | 0 | 313.09 | `GAP` (9/18 spp missing) |
| Animal Audio — MP3 Derived (9/18 spp) | 3D-1 | 106 | **0** | 106 | 36.10 | `GAP` (1:1 derivative) |
| Environmental Background Audio | 3B | 3 | 3 | 0 | 7.33 | `GAP` |
| Field Recordings Intake | 3E | 0 | 0 | 0 | 0.00 | `GAP` |
| Text Profiles, Taxonomy & Synonyms | 3 + 5A | 5 | 22 spp (25 profiles) | 0 | 0.22 | `READY WITH LIMITATIONS` |
| Ecological & Tabular WG Data (GloBI, etc.) | 5A | 14 | 14 | 0 | 11.66 | `READY WITH LIMITATIONS` |
| Terrain, Forest, Soil & Climate | 5B/5E | 14 | 14 | 0 | 49.46 | `READY WITH LIMITATIONS` |
| Surface Water Occurrence | 5D | 1 | 1 | 0 | 46.87 | `READY WITH LIMITATIONS` |
| Video Data | — | 0 | 0 | 0 | 0.00 | `GAP` (Stage 2) |

---

## 4. Audio Data Analysis

- **[VERIFIED] Counts & Formats:** **106** unique original animal recordings (`66` WAV, `23` M4A, `16` MP3, `1` AAC; `313.09 MB`) plus **106** 1:1 derived MP3s (`128 kbps`, `44.1 kHz` CBR, `36.10 MB`, `0` decode failures) and **3** environmental background OGG files (`7.33 MB`). Sources: `iNaturalist_Sound` (`86`), `audioBlast:TSA` (`16`), `GBIF_Sound` (`4`).
- **[VERIFIED] Sampling Rates & Technical Quality (66 WAVs byte-inspected):** `44,100 Hz` (`35`), `48,000 Hz` (`19`), `96,000 Hz` (`10`), `32,000 Hz` (`1`), `16,000 Hz` (`1`); `52` mono / `14` stereo; `16-bit` (`34`), `24-bit` (`14`), `32-bit` (`18`); `0` files with `>= 1%` sample clipping; `0` duration mismatches.
- **[VERIFIED] Durations:** Min `1.49 s`, median `12.21 s`, max `143.65 s` (`38.27 min` total across 106 animal clips). `1` clip is `< 2 s` and `13` clips are `< 5 s`.
- **[VERIFIED] Species Coverage & Severe Imbalance:** Only **9 / 18** animal species have audio:
  - *Birds:* *Halcyon smyrnensis* (`42`), *Pavo cristatus* (`18`), *Zosterops palpebrosus* (`3`).
  - *Amphibians:* *Duttaphrynus melanostictus* (`21`), *Hoplobatrachus tigerinus* (`1`), *Euphlyctis cyanophlyctis* (`1`).
  - *Mammals:* *Panthera pardus* (`16` museum WAVs from TSA), *Axis axis* (`2`), *Macaca radiata* (`2`).
  - *0 recordings:* All 3 insects (*Jamides celeno*, *Leptosia nina*, *Neptis hylas*), all 3 aquatic species (*Oreochromis niloticus*, *Ocypode ceratophthalmus*, *Etroplus suratensis*), and all 3 reptiles (*Calotes versicolor*, *Calotes calotes*, *Varanus bengalensis*).
- **[VERIFIED] Multi-species & Noise:** `0` explicit `"background"` or `"chorus"` flags appear in manifest `description` fields, and `0` multi-label species annotations exist (single target species label per file).
- **[UNESTABLISHED]** Signal-to-noise ratio (SNR), exact proportion of silence vs. vocalization per clip, and presence of unlabelled co-occurring species in field recordings have not been spectrographically measured.
- **[VERIFIED] Geography:** `0/106` missing lat/lon (`6/106` missing date); origin is mixed India + global/museum (e.g., TSA *Panthera pardus* museum recordings).

---

## 5. Image Data Analysis

- **[VERIFIED] General Biodiversity Images (Phase 3):** **4,245** unique valid images (`4,215` JPEG, `30` PNG; `3,528` iNaturalist, `717` GBIF) across **22 / 22** target species (`18` animals, `4` plants). Counts are ~192–200 per species except *Etroplus suratensis* (`112`) and *Calotes calotes* (`178`).
- **[VERIFIED] Resolutions:** Width `112–5184 px` (median `1024`), height `161–3456 px` (median `776`); only `6` images have `min(width, height) < 256 px`.
- **[VERIFIED] Bounding Boxes & Labels:** `image_records.csv` contains **0 bounding box columns** — all 4,245 images carry image-level species labels only.
- **[VERIFIED] Duplicates & Leakage Risks:** `0` exact SHA-256 duplicates on disk; `9` same-species dHash `<= 4` near-duplicate pairs; `3` cross-species dHash `<= 4` pairs; `84` multi-image observation groups (`262` images); `4` species have top-5 author share `>= 40%` (up to `65.2%` for *Etroplus suratensis*).
- **[VERIFIED] Camera-Trap Images:**
  - *India / Western Ghats:* **0 JPEGs on disk**. `Poomale` (`2006208`, `CC0`) is metadata-only (`1,650` rows linking to Wildlife Insights HTML pages).
  - *WildINTEL Spain (Phase 5H):* **100** `2400×1350` JPEGs (`70` events, **1 single camera deployment** `r0001-dona_0006`, `28` RGB / `72` likely IR monochrome, `10` blank, `10` unknown, `0` Indian species overlap). `observations.csv` has `bboxX/Y/Width/Height` columns, but **0 / 999** rows have non-empty bounding boxes.

---

## 6. Metadata and Taxonomy Analysis

- **[VERIFIED] Taxonomic & Text Profiles:** `25` species profiles (`22/22` species), `64` taxonomy rows, `524` vernacular/synonym rows, `449` habitat/distribution rows. **2 unresolved `order` conflicts** exist between Catalogue of Life and GBIF Backbone (*Oreochromis niloticus*, *Etroplus suratensis*: `Cichliformes` vs `Perciformes`). **0 / 22** IUCN conservation status rows are usable under commercial-compatible policy.
- **[VERIFIED] Ecological & Geospatial Context:**
  - `GloBI` (`3,872` biotic interaction rows across `22/22` species), `TreeGhatsData` (`2,580` rows), `WG Flora`, `GRIIS India`, `CamTrapAsia` (`5,167` tabular rows). `5` Dryad `CC0` WG datasets failed `HTTP 401`.
  - `13` verified GeoTIFFs (`Copernicus DEM 90m`, `Hansen GFC 30m`, `SoilGrids 250m`, `JRC Surface Water`, `ESA WorldCover 10m` AOI clips) and `1,040` `NASA POWER` monthly climate rows (`0` missing/sentinel cells).
- **[VERIFIED] Timestamps & Coordinates:** `0/4,245` Phase 3 images missing lat/lon or date; `0/106` audio missing lat/lon (`6/106` missing date); `1,460/1,650` Poomale camera-trap rows have fuzzed/masked coordinates.

---

## 7. Cross-Modal Association Analysis

**[VERIFIED]** Direct programmatic matching across all `4,245` Phase 3 images and `106` unique animal audio recordings yields:

| Association Key | Matched Pairs | Details |
| :--- | :---: | :--- |
| Exact `occurrence_or_observation_id` == `external_inat_obs_id` / `recording_or_obs_id` | **1** | `iNaturalist 148511144` (*Duttaphrynus melanostictus*) |
| Exact `original_observation_url` | **1** | `https://www.inaturalist.org/observations/148511144` |
| Same `scientific_name` + same `date` + `0.01°` (~1.1 km) lat/lon | **1** | Same observation (`2023-01-23`, `9.65, 77.18`) |
| Camera-trap (`Poomale` / `WildINTEL`) paired with audio | **0** | Poomale has 0 images & 0 audio; WildINTEL has 0 audio |

**[INFERRED]** Audio and image records in this repository come from **independent observations** (different animals, times, and often countries). Any architecture that fuses raw audio and image features as if they represent the same individual animal would be **scientifically invalid**.

---

## 8. Decision 1: Architecture Spectrum Recommendation

| Option | Description | Fit to Current Data | Disadvantages / Blockers | Cost | Verdict |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Spectrum A: Audio-Dominant** | BirdNET/Perch + audio embeddings + clustering + metadata | Poor | **9/18 animal species and 4/4 plants have 0 audio**; 4 covered species have only 1–3 clips. | Low | **Rejected** |
| **Spectrum B: Image-Dominant** | MegaDetector + DINOv2 + custom visual classifier + clustering | Good for images, incomplete for mission | Ignores 106 verified audio clips across 9 vertebrate/amphibian species and rich ecological/geospatial layers. | Low–Med | **Fallback only** |
| **Spectrum C: Multimodal (Visual-Anchored + Modular Audio + Ecology)** | Independent visual & audio embedding pipelines + ecological metadata priors + late evidence correlation | **Best fit** | Requires maintaining two lightweight inference branches and handling missing audio gracefully. | Low–Med | **RECOMMENDED** |

- **[RECOMMENDED]** Adopt **Spectrum C (Multimodal with independent modality pipelines)**, anchored by the **Visual pipeline** (`22/22` species, `4,245` images) and **Ecological/Geospatial priors** (`GloBI`, `WorldCover`, `DEM`, `NASA POWER`), with a modular **Audio pipeline** active for the `9` covered animal species and ready for Phase 3E field recordings.
- **Confidence Level:** **High**.

---

## 9. Decision 2: Model Selection Recommendation

### 9.1 Audio Models

| Model | Task | Supports Our Data? | Recognizes Target Indian Species? | Embeddings? | Fine-Tuning Needed? | Compute (4 GB VRAM / CPU) | Limitations |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **BirdNET (v2.4 / 3.0)** | Acoustic species classification & embedding | Yes (resamples to 48 kHz; 3s windows) | Partial: trained heavily on birds (some global/Indian birds); weak/absent on Indian frogs & mammals | Yes | Optional linear probe on embeddings for 9 covered spp | Very low (TFLite/ONNX runs on CPU) | Bird-centric; 4 of our 9 audio spp have 1–3 clips (too few to fine-tune). |
| **Perch (v2)** | General bioacoustic representation + classification | Yes (32 kHz, 5s windows) | Partial zero-shot; strong cross-taxa acoustic embeddings (birds, frogs, mammals) | Yes | Frozen embeddings + k-NN/linear head for covered spp | Low–Moderate (CPU or 4 GB GPU inference) | TF/JAX model size; short `< 5 s` clips (`13/106`) require zero-padding. |
| **CLAP** | Audio–text zero-shot & contrastive embedding | Yes | Weak on fine-grained Indian wildlife taxonomy | Yes | Yes, for species-level accuracy | Moderate–High (tight in 4 GB VRAM) | Generic AudioSet/LAION-Audio domain; poor taxonomic specificity. |
| **Custom Audio CNN/CRNN** | Supervised species classification | **No** (106 clips total; 4 spp have 1–3 clips) | Only if trained | Yes | Full training | Low | **Severe overfitting**; cannot generalize from 1–3 recordings. |

### 9.2 Vision Models

| Model | Task | Supports Our Data? | Recognizes Target Indian Species? | Embeddings? | Fine-Tuning Needed? | Compute (4 GB VRAM / CPU) | Limitations |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **DINOv2 (`vit_small` / `vit_base`)** | Self-supervised visual representation | Yes (4,245 images + 100 WildINTEL) | Not directly (no classification head); linear/prototype head easily learns all 22 spp | Yes | **No** (frozen backbone + linear/cosine/k-NN head) | **Fits 4 GB VRAM** (`vit_small`: ~22M params; `vit_base`: ~86M params in FP16) | Background bias on static camera traps if uncropped. |
| **MegaDetector V6** | Animal / human / vehicle bounding-box detection | Camera-trap frames (WildINTEL 100) | Class-agnostic (`animal`, `person`, `vehicle`) | No | No (pretrained) | Fits 4 GB VRAM (YOLOv9/RT-DETR compact variants) | Redundant on close-up iNat/GBIF photos; does not identify plants or species. |
| **EfficientNet-B0 / ResNet-50** | Supervised species classification | Yes (22 spp, ~190 imgs/spp) | Yes, after fine-tuning | Yes (penultimate layer) | **Yes** | Fits 4 GB VRAM (batch 16–32 FP16) | Weaker out-of-distribution/novelty embeddings than DINOv2; risks memorizing author/background bias. |

- **[RECOMMENDED] Initial Baselines:**
  1. **Vision:** **Frozen `DINOv2-small` (`vit_s14`)** (or `vit_b14` FP16) feature extraction + **logistic regression / cosine prototype classifier** over the 22 target species.
  2. **Camera-Trap Pre-Filter:** **MegaDetector V6 (compact)** applied *only* to camera-trap streams (`WildINTEL` and future WG camera traps) to filter blanks and crop animals before DINOv2 embedding.
  3. **Audio:** **BirdNET** (for fast CPU-friendly baseline + bird logits) and **Perch** (for bioacoustic embeddings across birds, amphibians, and mammals) with a lightweight k-NN/prototype head on the 9 covered species.
- **[RECOMMENDED] Defer:** Fine-tuned `EfficientNet`/`ConvNeXt` (evaluate *after* grouped 70/15/15 splits are generated), `CLAP`, and any custom audio neural network.
- **Confidence Level:** **High**.

---

## 10. Decision 3: Multimodal Fusion Strategy Recommendation

| Strategy | Mechanism | Paired Data Requirement | Handles Missing Modalities? | Risk of False Co-Occurrence | Compute Cost | Verdict |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **1. Late Fusion (Evidence Correlation)** | Independent visual, audio, and ecological/geo scores combined at decision/reporting level | **None required** (works with 0–1 paired obs) | **Yes (native)** | **Zero** (only correlates when same `eventID`/`obs_id` or site+time window) | Very Low | **RECOMMENDED** |
| **2. Intermediate Fusion** | Concatenate/project learned audio + visual embeddings | High (hundreds of paired obs) | Poor (requires imputation) | High if naively paired | Moderate | **Not viable now** |
| **3. Early Fusion** | Combine raw inputs/low-level features before prediction | High (time-synchronized pairs) | No | Very High | Moderate | **Not viable** |
| **4. Trainable Fusion (Cross-Attention)** | Learnable cross-modal attention over audio & image tokens | Very High (1,000+ paired obs) | Requires masking training | High | High (>4 GB VRAM) | **Not viable now** |

- **[RECOMMENDED]** Implement **Late Fusion (Option 1)**:
  - Each observation is scored independently by its available modality model (**Visual** or **Audio**).
  - **Ecological & Geospatial Metadata** (`ESA WorldCover`, `Copernicus DEM`, `NASA POWER`, `GloBI`) acts as a **soft habitat plausibility prior** (never a hard override).
  - Audio and visual predictions are combined **only** when an explicit shared identifier exists (`observation_id`, `deploymentID` + overlapping `eventStart`/`eventEnd`).
- **Upgrade Criterion:** Upgrade to Intermediate or Cross-Attention fusion **only if** future field collection yields **>= 500–1,000 verified, co-occurring audio-image pairs** from synchronized camera-trap + acoustic sensors.
- **Confidence Level:** **Very High**.

---

## 11. Decision 4: Unknown-Species & Novelty-Detection Strategy

**[VERIFIED]** The repository currently contains **no labelled "unknown species" validation set** (WildINTEL has `10` `unknown` and `5` generic `animal` frames from Spain, not Western Ghats).

| Technique | Modality Fit | Handles Unlabelled Unknowns? | Distinguishes Noise vs. Novelty? | Groups Recurring Unknowns? | Verdict |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Quality / Signal Gate** | Both | N/A (pre-filter) | **Yes (primary defense)** | No | **RECOMMENDED (Stage 1)** |
| **Prototype Cosine + Mahalanobis Distance** | Both (DINOv2 / Perch) | Yes | Partial (needs quality gate) | No | **RECOMMENDED (Stage 2)** |
| **Energy-based / Entropy Score** | Classifier logits | Yes | No (high entropy on noise) | No | **RECOMMENDED (Secondary uncertainty)** |
| **HDBSCAN Clustering** | Both (embeddings) | Yes | Filters singletons (`-1`) | **Yes** | **RECOMMENDED (Stage 3)** |
| **Isolation Forest / LOF** | Tabular/Embeddings | Yes | No | No | Evaluate later |

- **[RECOMMENDED] 4-State Scientific Triage Pipeline:**
  1. **Quality & Signal Gate (Pre-filter):** Flag `poor_quality_or_noise` *before* novelty scoring — images with `min_side < 256 px` or MegaDetector `blank`/empty; audio `< 2.0 s`, low RMS energy, or high clipping.
  2. **Known vs. Uncertain vs. Potentially Unfamiliar:** Compute L2-normalized **DINOv2** (vision) or **Perch/BirdNET** (audio) embeddings. Measure **maximum cosine similarity to known species prototypes** and **Mahalanobis distance** to known class distributions, alongside classifier **entropy/energy**:
     - `known`: High prototype similarity + low entropy.
     - `uncertain_known`: Moderate similarity or boundary confusion between two known species (e.g., *Calotes versicolor* vs. *Calotes calotes*).
     - `potentially_unfamiliar_biological`: Passes quality gate, yet distant from all known prototypes (`distance > threshold`).
  3. **Pattern Grouping:** Run **HDBSCAN** on `potentially_unfamiliar_biological` embeddings to group recurring unfamiliar observations into candidate clusters.
  4. **Human Prioritization:** Rank clusters for expert review by `(cluster_size × signal_quality × ecological_plausibility)`. **The system must never assert a "new species" automatically.**
- **Confidence Level:** **High**.

---

## 12. Agent Architecture Evaluation

- **[RECOMMENDED]** Do **NOT** build a multi-agent swarm or LangGraph pipeline for core execution:
  1. **Data Intelligence & Preprocessing** → **Ordinary Python modules** (already implemented in `src/dataset/` and `src/preprocessing/`; deterministic, testable, fast).
  2. **Multimodal Analysis & Novelty Detection** → **Ordinary Python modules / batch pipeline** (PyTorch/ONNX/scikit-learn; reproducible, zero LLM hallucination risk).
  3. **Scientific Explanation & Investigation Assistant** → **Single lightweight Python service / tool-calling assistant** (optional `ollama` / `langchain` wrapper over `datasets/text/species_profiles.jsonl` and `GloBI` CSVs) that summarizes evidence *only* from retrieved records.
- **Confidence Level:** **Very High**.

---

## 13. Hardware and Computational Feasibility

| Resource | `configs/training_config.yaml` (Assumed) | Actual Verified Environment | Impact |
| :--- | :--- | :--- | :--- |
| **OS** | Windows 11 | `Windows-11-10.0.26300-SP0` | Matches |
| **Python** | Not specified (3.14 in `requirements.txt`) | `Python 3.13.5` (no `.venv` found) | `rasterio` missing in system Python |
| **GPU** | `NVIDIA RTX 5050` | **`NVIDIA GeForce RTX 2050`** (`Driver 566.07`, `CUDA 12.7`) | **Half the assumed VRAM** |
| **VRAM** | `8 GB` | **`4096 MiB` (4 GB)** | Limits batch size & model size (use FP16, `vit_small`/`vit_base`, frozen backbones) |
| **System RAM** | `16 GB` | **`15.82 GB` total** (`4.47 GB` free at check) | Stream batches; avoid loading all rasters/embeddings at once |
| **Disk Free** | — | **`225.87 GB` free** on `D:\OotyHacks` | Sufficient for models & embeddings |
| **ML Libraries** | `torch`, `torchvision`, `timm` (commented) | **`torch 2.14.1+cpu`** (CPU-only!), `transformers 5.18.0`, `tensorflow 2.21.0`, `scikit-learn 1.8.0` | **Must install CUDA PyTorch + `timm`/`torchvision`/`librosa`/`hdbscan`** before GPU runs |

**[INFERRED] Feasibility:** Frozen **DINOv2-small/base** (FP16) and **MegaDetector V6 compact** can run locally on the **RTX 2050 (4 GB VRAM)** with `batch_size=8–16` once CUDA PyTorch is installed. **BirdNET** and **HDBSCAN/scikit-learn** run comfortably on CPU. Cloud GPU (e.g., Colab/Kaggle T4 16 GB) is only needed if fine-tuning large vision/audio backbones end-to-end.

---

## 14. Risks, Limitations, and Unresolved Questions

1. **[VERIFIED] Zero India/WG Camera-Trap Images:** `Poomale` has 0 JPEGs; `WildINTEL` is 100% single-camera Spain data.
2. **[VERIFIED] 50% Audio Species Gap:** 9/18 animal species have 0 audio; 4 covered species have 1–3 clips.
3. **[VERIFIED] Leakage Traps:** 84 multi-image observation groups, 4 species with `>= 40%` single-author concentration, 106 derived MP3s (must never split across train/test), and 100% single-camera WildINTEL deployment.
4. **[VERIFIED] Hardware/Config Mismatch:** `training_config.yaml` targets 8 GB RTX 5050, but hardware is 4 GB RTX 2050 with CPU-only `torch`.
5. **[UNESTABLISHED] Unresolved Questions:** (a) Whether Wildlife Insights / Poomale JPEGs can be exported directly; (b) Whether `Phase 5I` was skipped intentionally; (c) Whether `LILA` `CDLA-Permissive-1.0` will be approved by the team.

---

## 15. Recommended Implementation Roadmap

1. **Environment Alignment (First):** Update `configs/training_config.yaml` (`RTX 2050`, `4 GB VRAM`), restore/install `rasterio` (so all 22 test files pass), and install CUDA-enabled `torch` + `torchvision` + `timm` + `librosa` + `hdbscan`.
2. **Leakage-Resistant Splits:** Run `src/preprocessing/dataset_splitter.py` on the 4,245 Phase 3 images (grouping by `original_observation_id` + author/dHash clusters) and separately on the 106 original animal audio clips (excluding derived MP3s from independent counts).
3. **Vision Baseline:** Extract frozen `DINOv2-small` embeddings (`4,245` images) → train & evaluate a calibrated cosine/linear classifier in `src/training/` and `src/evaluation/`.
4. **Audio Baseline:** Extract `BirdNET` / `Perch` embeddings (`106` original clips) → evaluate k-NN/prototype classification on the 9 covered species.
5. **Novelty & Late-Fusion Triage:** Implement the 4-state quality-gated novelty scorer (`known`, `uncertain_known`, `poor_quality_or_noise`, `potentially_unfamiliar_biological`) + HDBSCAN clustering + ecological/geospatial context card (`GloBI`, `WorldCover`, `NASA POWER`).
6. **Optional Investigation UI/Assistant:** Build a thin Streamlit/FastAPI viewer surfacing top unfamiliar clusters and verified ecological metadata.
