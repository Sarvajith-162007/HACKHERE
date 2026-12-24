# Phase 4 — Comprehensive Biodiversity Dataset Discovery Report

> **Mode:** Discovery and inventory ONLY (`0` new image/audio/video files downloaded; `0` existing assets modified).

## 1. Existing Protected Inventory (Unchanged)
- **Verified images:** `4,245` (`2372.31` MB)
- **Original animal audio:** `106` + **Environmental background:** `3` (`320.41` MB combined)
- **Validated MP3 dataset:** `106` (`36.1` MB, `9/18` animal species covered)
- **Text & taxonomy:** `25` descriptions, `64` taxonomy rows, `449` distribution rows, `524` vernacular/synonym rows, `22` conservation pointers

## 2. Live API Verification Totals (2026-12-21)
- **GBIF South Asia (IN/LK/NP/BT/BD/PK):** `65,513,150` occurrences
- **GBIF India (`country=IN`):** `57,485,733` occurrences
- **GBIF Western Ghats bbox (`8°–21.5°N, 72.5°–77.5°E` in `IN`):** `21,518,322` occurrences
- **OBIS Global:** `247,069,394` occurrences
- **OBIS India EEZ approx bbox (`68°–96°E, 6°–24°N`):** `527,177` occurrences
- **GloBI target-species live check:** `22/22` species returned biotic interactions

## 3. Master Inventory Summary
- **Total datasets catalogued:** `78`
- **Verified and suitable:** `41`
- **Potentially suitable; further verification required:** `16`
- **Relevant but licence restricted:** `13`
- **Relevant but access restricted:** `3`
- **Duplicate or substantially overlapping:** `3`
- **Not relevant to the project:** `2`

## 4. Category Coverage (A–K)
| Code | Category | Discovered | Verified Suitable | Needs Verification | Licence Restricted | Access Restricted | Duplicate/Overlap | Acquired Partial | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| A | Image datasets | 18 | 8 | 5 | 4 | 0 | 1 | 2 | covered_partial |
| B | Audio datasets | 15 | 5 | 3 | 4 | 2 | 0 | 4 | covered_partial |
| C | Video datasets | 6 | 2 | 2 | 2 | 0 | 0 | 0 | ready_to_acquire |
| D | Text and taxonomy datasets | 33 | 22 | 6 | 4 | 1 | 0 | 5 | covered_partial |
| E | Geospatial datasets | 33 | 21 | 4 | 5 | 2 | 1 | 2 | covered_partial |
| F | Environmental datasets | 8 | 4 | 3 | 1 | 0 | 0 | 0 | ready_to_acquire |
| G | Habitat and ecosystem datasets | 26 | 17 | 5 | 1 | 1 | 1 | 0 | ready_to_acquire |
| H | Temporal and biodiversity monitoring datasets | 32 | 23 | 4 | 3 | 2 | 0 | 2 | covered_partial |
| I | Behaviour and ecological relationship datasets | 7 | 4 | 2 | 1 | 0 | 0 | 0 | ready_to_acquire |
| J | Scientific annotations and validation datasets | 25 | 11 | 7 | 6 | 0 | 0 | 3 | covered_partial |
| K | Additional scientific datasets | 7 | 3 | 3 | 0 | 0 | 1 | 0 | ready_to_acquire |

## 5. Key Verified Complementary Datasets
- **`DS_INAT_API_LIVE`** — iNaturalist Observations API (Images & Sounds) (`1_Western_Ghats`, `Selective per-species (acquired: ~2.0 GB images + ~80 MB audio subset)`, `Mixed per observation/media (CC0, CC-BY, CC-BY-SA, CC-BY-NC, All Rights Reserved)`)
- **`DS_GBIF_GLOBAL`** — GBIF Occurrence & Multimedia Infrastructure (`1_Western_Ghats`, `Selective API queries (media hosted externally by publishers)`, `Mixed per dataset & per media record (CC0, CC-BY, CC-BY-NC; SA on media only)`)
- **`DS_GBIF_IBP_PUB`** — India Biodiversity Portal publication grade dataset (`1_Western_Ghats`, `Small–medium (tabular metadata; external media URLs vary)`, `CC-BY 4.0`)
- **`DS_GBIF_SPIDERINDIA`** — SpiderIndia citizen science occurrence records (`2_India`, `Small (<10 MB metadata)`, `CC0 1.0`)
- **`DS_GBIF_BISLE_FROG`** — Bisle Frog Watch: Long-term Amphibian Observations from the Western Ghats, India (`1_Western_Ghats`, `Very small (<1 MB)`, `CC-BY 4.0`)
- **`DS_GBIF_WII_HERBARIUM`** — WII Herbarium Dataset (`2_India`, `Small (<5 MB metadata)`, `CC-BY 4.0`)
- **`DS_GBIF_IFP_HERBARIUM`** — Herbarium of the French Institute of Pondicherry (`1_Western_Ghats`, `Small–medium metadata`, `CC-BY 4.0`)
- **`DS_GBIF_MANAR_NILGIRIS`** — Vegetation survey of plant species within Manar estate region in the southern Nilgiris, India (`1_Western_Ghats`, `Very small (<1 MB)`, `CC-BY 4.0`)
- **`DS_GBIF_ZSI_PLAZI_SUBSETS`** — Zoological Survey of India digitized treatments via Plazi/GBIF (spiders & sea turtles) (`2_India`, `Very small (<1 MB)`, `CC0 1.0`)
- **`DS_PLANTNET_300K_V2`** — Pl@ntNet-300K v2 (`4_Global`, `39,908.88 MB (~38.97 GB)`, `Zenodo API lists CC-BY-4.0, BUT per-image CSV is 99.85% CC-BY-SA (305,614) + minor NC tags`)
- **`DS_DEEPFISH`** — DeepFish Underwater Benchmark Dataset (`4_Global`, `~7.1 GiB compressed archive`, `CC-BY 4.0`)
- **`DS_LILA_CALTECH_CT`** — Caltech Camera Traps (CCT) (`4_Global`, `Large (multi-GB cloud bucket); JSON metadata cached locally`, `CDLA-Permissive-1.0`)
- **`DS_LILA_WCS_CT`** — WCS Camera Traps (`4_Global`, `Very large (tens–hundreds of GB; selective cloud fetch possible)`, `CDLA-Permissive-1.0`)
- **`DS_LILA_DESERT_LION`** — Desert Lion Conservation Camera Traps (Images & Videos) (`4_Global`, `unknown / multi-GB cloud bucket`, `CDLA-Permissive-1.0`)
- **`DS_LILA_NZ_THERMAL`** — New Zealand Wildlife Thermal Imaging Videos (`4_Global`, `unknown / large cloud archive`, `CDLA-Permissive-1.0`)
- **`DS_AUDIOBLAST_TSA`** — Tierstimmenarchiv (TSA) via BioAcoustica / audioBlast (`4_Global`, `Acquired: 197.25 MB (16 WAVs); individual files up to >40 MB`, `CC BY-SA 3.0 DE (individually verified across 106 detail pages)`)
- **`DS_WIKIMEDIA_ENV_AUDIO`** — Wikimedia Commons Open Wildlife & Environmental Audio (`4_Global`, `Selective (~7.3 MB acquired for 3 OGGs)`, `Mixed per file (CC0, CC-BY, CC-BY-SA, PD; verify every file)`)
- **`DS_INSECTSET459`** — InsectSet459 (Orthoptera & Cicadidae Bioacoustics) (`4_Global`, `79,788.14 MB (~77.92 GB)`, `CC-BY 4.0 (verify individual underlying recording attributions if bundled)`)

## 6. Key Licence / Access Traps Flagged
- **`DS_PEADETECT_EXCLUDED`:** Zenodo API badge says `cc-by-4.0`, but `README.txt` Sec 5.1 explicitly declares `CC BY-NC 4.0` (87% Xeno-canto NC clips).
- **`DS_PLANTNET_300K_V2`:** Zenodo record lists `cc-by-4.0`, but per-image CSV is 99.85% `cc-by-sa` + minor NC rows.
- **`DS_OBIS_INDOBIS`:** Aggregate export is `CC-BY-NC`; commercial-safe reuse requires filtering to `CC0`/`CC-BY` source datasets.
- **`DS_EBIRD_EBD_RAW` vs `DS_EBIRD_EOD_GBIF`:** Raw EBD is non-commercial; GBIF EOD edition is `CC-BY 4.0`.
- **`DS_WORLDCLIM_V2` & `DS_WDPA_PROTECTED_PLANET` & `DS_IUCN_RED_LIST`:** Non-commercial restrictions; prefer `ERA5` + `CHIRPS` + `SoilGrids` + open government boundaries.
- **`DS_INSECTSET459` (77.9 GB) & `DS_DRYAD_CAMEROON_AUDIO` (176 GB):** Exceed local free disk (~44.81 GB); Cameroon dataset also wrong region.

## 7. Next Step (Awaiting User Approval)
Review [phase4_priority_acquisition_plan.md](phase4_priority_acquisition_plan.md), [phase4_missing_data_requirements.md](phase4_missing_data_requirements.md), and [phase4_organiser_data_intake_template.csv](../metadata/phase4_organiser_data_intake_template.csv). Approve **Tier 1** lightweight datasets first before any downloads begin.
