# HACKHERE Architecture — Phase 1 (Dataset Infrastructure)

## Overview

Phase 1 builds a safe, modular, metadata-first biodiversity dataset pipeline for **OOTY HACKS 2026 — Mission 02: Beyond the Canopy**.

No model training, UI, or full-dataset downloads occur in this phase.

## Pipeline Data Flow

```text
External Dataset Metadata (JSON / CSV / TSV / Directory Listings)
                         │
                         ▼
   [DatasetRegistry] + [DatasetInspector + Source Adapters]
     - Inspects species counts, licences, geo & group IDs
     - Never downloads images automatically
                         │
                         ▼
         [TaxonomyMapper] (validate_taxonomy)
     - Scientific names as canonical species identity
     - Rejects unidentified / ambiguous / genus-only labels
                         │
                         ▼
     [DatasetSelector]  ◄── configs/{animal,plant}_config.yaml
     - Exact scientific-name filtering
     - Per-species max_images limit & optional licence filter
     - Outputs datasets/metadata/download_manifest.csv
     - Outputs datasets/metadata/species_catalog.csv
                         │
                         ▼
     [SelectiveDownloader] (dry_run=True by default)
     - Resumable incremental download or local non-destructive copy
     - Stores images under datasets/<kingdom>/<category>/<species_id>/image_XXXXXX.<ext>
     - Logs failures to datasets/metadata/failed_downloads.csv
                         │
                         ▼
     [ImageValidator] + [DuplicateDetector] + [LabelCleaner]
     - Checks integrity, format, dimensions, SHA-256, dHash
     - Never deletes or silently discards invalid files
     - Records status in datasets/metadata/image_records.csv
                         │
                         ▼
     [DatasetSplitter]
     - Leakage-resistant grouped 70 / 15 / 15 splits
     - Groups by collection_or_recording_id -> location_id -> original_observation_id
     - Reports insufficient-image species explicitly
     - Writes datasets/splits/{animals,plants}_{train,validation,test}.csv
       (no image file duplication)
```

## Key Design Decisions

1. **Metadata-first safety**: `dataset_config.yaml` sets `allow_downloads: false` and `dry_run: true`. All example selections in `animal_config.yaml` and `plant_config.yaml` have `enabled: false`.
2. **Canonical scientific identity**: Every species folder uses `make_species_id(scientific_name)` (e.g., `pavo_cristatus`, `hibiscus_rosa_sinensis`). Two common names are never assumed to match.
3. **Zero silent discards**: Corrupted files, missing locators, licence-filtered rows, invalid taxonomy labels, and failed HTTP downloads are all explicitly logged or counted.
4. **Hardware-aware streaming**: SHA-256 hashing, HTTP downloads, and manifest processing operate file-by-file or in batches to fit comfortably on Windows 11 with 16 GB RAM and prepare cleanly for future 8 GB VRAM (RTX 5050) GPU training.
5. **No image duplication**: Split manifests store `relative_image_path` pointers only.

## Future Phases (Placeholders Only)

- `src/training/`: Model training pipelines for animals and plants (not started).
- `src/evaluation/`: Classification metrics and evaluation reporting (not started).
- `app/backend/` & `app/frontend/`: Discovery platform API and UI (not started).
- Multimodal features (bioacoustics, live camera, video, unknown-pattern discovery) are out of scope for Phase 1.

## Stage 8A Soundscape Multilabel Pipeline (Current Extension)

- **Segmentation (`src/dataset/phase8_soundscape_segments.py`):** Converts `datasets/audio/soundscape_data/` (1,115 32 kHz mono FLAC recordings, 45 sites) into 16,581 valid 5.0 s multilabel windows preserving `recording_id`, `site_code`, time-frequency bounds (`min_low_freq_hz`, `max_high_freq_hz`), and excluding invalid (`end <= start`) and `"????"` annotations.
- **Leakage-Safe Splits (`src/preprocessing/phase8_soundscape_splits.py`):** Enforces independent `recording_heldout` (47 eligible species) and `site_heldout` (39 eligible species) splits under `datasets/phase8/splits/`, verified against Stages 1–7 via SHA-256 (`0` cross-dataset duplicates).
- **Separate Embedding Spaces (`src/training/phase8_feature_extraction.py`):** Extracts and persists BirdNET 3.0 (`1,280`-dim) and Perch v2 (`1,536`-dim) embeddings separately under `datasets/phase8/embeddings/`; embeddings are never concatenated.
- **Multilabel Classification & Reporting (`src/training/phase8_multilabel_eval.py`):** Evaluates `OneVsRestClassifier(LogisticRegression)`, `RandomForestClassifier`, and `OneVsRestClassifier(CalibratedClassifierCV(LinearSVC))` with validation-only threshold calibration, reporting both segment-level and max-pooled recording-level metrics under `datasets/phase8/reports/`.
