# Phase 5A — Priority Biodiversity Dataset Acquisition Report

- **Total batch size:** **`11.664 MB`** (`<= 50.00 MB` budget: `True`)
- **Datasets attempted:** `15` (`{'acquired_complete': 10, 'failed': 5}`)
- **Valid files acquired/verified:** `14` | **Failures logged:** `17`
- **GloBI interactions acquired:** `3,872` across `22/22` target species
- **Missing Wikipedia plant summaries recovered:** `2/2` (`Asystasia gangetica, Calotropis gigantea`)
- **Raw images / camera-trap photos / audio / videos downloaded:** `0 / 0 / 0 / 0`

## Dataset Status Breakdown
| Dataset ID | Licence | Files Valid | Failed | MB | Records/Members | Status |
|---|---|---:|---:|---:|---:|---|
| `DS_ZENODO_TREEGHATSDATA` | `CC-BY` | 1 | 0 | 0.7945 | 2580 | `acquired_complete` |
| `DS_ZENODO_WG_FLORA` | `CC-BY` | 1 | 0 | 0.9221 | 11 | `acquired_complete` |
| `DS_DRYAD_WG_REPTILES` | `CC0` | 0 | 4 | 0.0000 | 0 | `failed` |
| `DS_DRYAD_WG_FROGS` | `CC0` | 0 | 3 | 0.0000 | 0 | `failed` |
| `DS_DRYAD_WG_HORNBILLS` | `CC0` | 0 | 2 | 0.0000 | 0 | `failed` |
| `DS_DRYAD_WG_FLOWERING` | `CC0` | 0 | 4 | 0.0000 | 0 | `failed` |
| `DS_DRYAD_TIGERS_INDIA_CT` | `CC0` | 0 | 4 | 0.0000 | 0 | `failed` |
| `DS_GBIF_BISLE_FROG` | `CC-BY` | 1 | 0 | 0.0091 | 254 | `acquired_complete` |
| `DS_GBIF_MANAR_NILGIRIS` | `CC-BY` | 1 | 0 | 0.0475 | 1111 | `acquired_complete` |
| `DS_GRIIS_INDIA` | `CC-BY` | 1 | 0 | 0.0683 | 2176 | `acquired_complete` |
| `DS_GBIF_VALPARAI_SEED_PRED` | `CC-BY` | 1 | 0 | 0.0312 | 779 | `acquired_complete` |
| `DS_CAMTRAPASIA_TABULAR` | `CC-BY` | 3 | 0 | 1.2107 | 5167 | `acquired_complete` |
| `DS_ZENODO_WG_BUTTERFLIES` | `CC-BY` | 1 | 0 | 1.2119 | 1 | `acquired_complete` |
| `DS_GLOBI_INTERACTIONS` | `CC-BY` | 2 | 0 | 7.3668 | 3872 | `acquired_complete` |
| `DS_WIKIPEDIA_EN_TEXT` | `CC-BY-SA` | 2 | 0 | 0.0014 | 2 | `acquired_complete` |

## Camera-Trap Image Verification Finding
0 raw camera-trap images downloaded: LILA sets use CDLA-Permissive-1.0 (held for approval); GBIF WII Rajaji is CC-BY-NC 4.0 (excluded); GBIF WG MACHINE_OBSERVATION CC-BY-SA/CC0 hits were Xeno-canto audio spectrograms (rejected). Tabular CC-BY/CC0 camera-trap datasets (CamTrapAsia, Dryad Tigers in India) were acquired instead.

## Protected Existing Assets (Untouched)
- `4,245` verified images | `106` original animal audio | `3` environmental audio | `106` validated MP3s | existing `datasets/text/` & Phase 1–4 manifests/reports.

## Next Step (Awaiting User Approval)
Approve whether to (a) allow `CDLA-Permissive-1.0` for selective `LILA` camera-trap image subsets (e.g., `Caltech Camera Traps` / `WCS Camera Traps` JSON-filtered), (b) supply/download the 5 `CC0` Dryad datasets manually via browser (`datadryad.org` API v2 file downloads return `HTTP 401` without auth), and/or (c) proceed to AOI-clipped Tier 2 geospatial/environmental rasters.
