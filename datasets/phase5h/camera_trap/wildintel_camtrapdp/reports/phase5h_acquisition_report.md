# Phase 5H — Controlled WildINTEL Camera-Trap Acquisition Report

- **Dataset ID:** `CT5G_HF_WILDINTEL_CAMTRAPDP` (`wildintelproject/wildintelcamtrapdp`)
- **Pinned commit SHA:** `00444b77babb17c6255e4d3d3fa3b8df08d5524a`
- **Project:** `DONA_24` (Trapper project ID `34`)
- **Verified licence:** `CC-BY 4.0` for **both** `data` and `media` scopes (`datapackage.json`, `LICENSE`, `CITATION.cff`)
- **Geographic separation:** **Spain — Doñana National Park** (strictly isolated under `datasets/phase5h/camera_trap/wildintel_camtrapdp/`; never mixed with India/Western Ghats or Poomale).
- **Videos / resizing / augmentation / splitting / training:** `0` videos, none performed.

## Acquisition & Validation Summary
- **Selected images:** `100` (from `999` public JPEGs; deterministic seed `20261221`)
- **Downloaded / skipped-existing / failed:** `100` / `0` / `0`
- **Valid JPEGs (Pillow decoded):** `100` (`invalid=0`)
- **Upstream SHA-256 verified:** `100` / `100`
- **Exact duplicates (batch / cross-Phase 3):** `0` / `0`
- **Near-duplicate pairs (dHash ≤ 6, flagged non-destructively):** `1638` pairs across `87` images
- **Distinct events sampled:** `70` (single deployment `r0001-dona_0006`)
- **Storage:** `45.21 MB` images + `0.57 MB` metadata = **`45.79 MB`**

## Lighting & Pixel Mode Breakdown
- **UTC lighting estimate:** `{'daytime_estimate_utc': 20, 'twilight_estimate_utc': 11, 'night_estimate_utc': 69}`
- **Pixel mode (IR-like monochrome vs RGB color):** `{'color_rgb': 28, 'likely_ir_monochrome': 72}`
- **Resolutions:** `{'2400x1350': 100}`

## Species & Class Coverage
| Observation Type | Scientific Name | Rank | Available (999) | Selected | Valid | Events | Multi-Indiv |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `animal` | *Leporidae* | `family_level` | 305 | 16 | 16 | 16 | 6 |
| `animal` | *Oryctolagus cuniculus* | `species_level` | 102 | 15 | 15 | 15 | 8 |
| `animal` | *Sus scrofa* | `species_level` | 45 | 14 | 14 | 8 | 0 |
| `animal` | *Cervidae* | `family_level` | 71 | 12 | 12 | 11 | 1 |
| `animal` | *Cervus elaphus* | `species_level` | 23 | 12 | 12 | 5 | 2 |
| `blank` | *(unidentified)* | `no_taxon` | 188 | 10 | 10 | 10 | 0 |
| `unknown` | *(unidentified)* | `no_taxon` | 249 | 10 | 10 | 10 | 0 |
| `animal` | *(unidentified)* | `no_taxon` | 10 | 5 | 5 | 3 | 0 |
| `animal` | *Lepus granatensis* | `species_level` | 3 | 3 | 3 | 3 | 1 |
| `animal` | *Dama dama* | `species_level` | 2 | 2 | 2 | 2 | 0 |
| `animal` | *Herpestes ichneumon* | `species_level` | 1 | 1 | 1 | 1 | 0 |

## Attribution
> Santiago Gutiérrez Zapata (2026). Wildintel Camtrapdp (Version 1.0) [Data set]. University of Huelva / WildINTEL project (https://wildintel.eu/). Hugging Face: https://huggingface.co/datasets/wildintelproject/wildintelcamtrapdp. Licensed under CC-BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

## Known Limitations
- Single camera deployment (`r0001-dona_0006`); `cameraID`, `cameraModel`, `habitat`, `exifData`, and bounding-box columns are empty upstream.
- `Leporidae` and `Cervidae` are family-level annotations (retained distinctly, never collapsed into species).
- `datapackage.json` lists *Homo sapiens* at project level, but `0` human rows appear in public `observations.csv` (redacted upstream).
- European fauna — **zero** overlap with our 22 India/Western Ghats target species.
