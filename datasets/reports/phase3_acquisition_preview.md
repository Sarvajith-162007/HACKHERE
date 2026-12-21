# Phase 3 – Step 1: Biodiversity Image Acquisition Preview (Corrected)

Generated: `2026-12-20T03:00:31+00:00`

> **NO image binaries were downloaded in this step.** URL accessibility and file sizes were measured via HTTP `HEAD` only.

## Approved Settings & Review Corrections Applied

- **Permitted licences:** `CC-BY, CC-BY-SA, CC0` (strictly excludes `CC-BY-NC*`, `CC-BY-ND*`, missing/unknown)
- **Target max per species:** `200` (22-species shortlist unchanged)
- **Sources:** GBIF API + targeted iNaturalist REST API (resolved to **`large` 1024px**, zero `square` 75×75 thumbnails)
- **Museum specimens:** All GBIF `PRESERVED_SPECIMEN` records excluded from primary selection and archived separately in `datasets/metadata/phase3_excluded_specimens.csv`
- **Attribution policy:** Recovered from original GBIF occurrence fields (`recordedBy`, `institutionCode`, `datasetName`) where available; `CC-BY`/`CC-BY-SA` without meaningful attribution are excluded; `CC0` remains eligible without attribution

## Exact Candidate Arithmetic Reconciliation

| Bucket | Count |
|---|---:|
| Total candidate records fetched | 8,231 |
| Approved licences total (`CC0` / `CC-BY` / `CC-BY-SA`) | 7,949 |
| ↳ Approved cross-source duplicates (GBIF syndicating iNat) | −2,047 |
| ↳ Approved exact duplicate URLs | −15 |
| **= Approved unique candidates** | **5,887** |
| Disallowed / missing licence total | 282 |
| ↳ Disallowed unique | 279 |
| ↳ Disallowed exact duplicate URLs | 3 |
| Check: Approved total + Disallowed total | 8,231 |
| Check: All duplicate URLs (`approved` + `disallowed`) | 18 (15 + 3) |

## Portfolio Summary

- **Proposed species:** 22 (Birds, Insects, Mammals, Aquatic, Reptiles, Amphibians, Plants)
- **Selected for preview (capped at 200/sp):** **4,268**
- **Excluded `PRESERVED_SPECIMEN` records (archived separately):** 88
- **Attribution status (selected):** `{'present': 4044, 'recovered': 224}`
- **Source distribution (selected):** `{'iNaturalist_API': 3537, 'GBIF': 731}`
- **Licence distribution (selected):** `{'CC-BY': 3204, 'CC-BY-SA': 653, 'CC0': 411}`
- **Geography distribution (selected):** `{'western_ghats': 3470, 'global': 560, 'india': 238}`
- **URL HEAD check summary (all candidates):** `{'accessible': 257, 'unchecked': 7947, 'broken': 1, 'non_image': 26}`
- **Insufficient species (< 200 selected):** 4 / 22

## Per-Species Preview Table

| Kingdom | Category | Scientific Name | Common Name | Fetched | Approved Unique | Excl. Spec. | Excl. Attr. | Selected | HEAD OK / Checked | Sources |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| animals | birds | *Pavo cristatus* | Indian Peafowl | 400 | 352 | 0 | 0 | **200** | 12/12 | GBIF:6, iNaturalist_API:194 |
| animals | birds | *Halcyon smyrnensis* | White-throated Kingfisher | 400 | 335 | 0 | 0 | **200** | 12/12 | GBIF:6, iNaturalist_API:194 |
| animals | birds | *Zosterops palpebrosus* | Indian White-eye | 400 | 223 | 0 | 0 | **200** | 12/12 | GBIF:6, iNaturalist_API:194 |
| animals | insects | *Jamides celeno* | Common Caerulean | 400 | 320 | 0 | 0 | **200** | 12/12 | GBIF:6, iNaturalist_API:194 |
| animals | insects | *Leptosia nina* | Psyche | 400 | 308 | 0 | 0 | **200** | 12/12 | GBIF:6, iNaturalist_API:194 |
| animals | insects | *Neptis hylas* | Common Sailor | 400 | 312 | 0 | 0 | **200** | 12/12 | GBIF:6, iNaturalist_API:194 |
| animals | mammals | *Panthera pardus* | Leopard | 400 | 303 | 0 | 1 | **200** | 12/12 | GBIF:102, iNaturalist_API:98 |
| animals | mammals | *Axis axis* | Chital | 400 | 236 | 0 | 0 | **200** | 12/12 | GBIF:8, iNaturalist_API:192 |
| animals | mammals | *Macaca radiata* | Bonnet Macaque | 400 | 336 | 0 | 0 | **200** | 12/12 | GBIF:6, iNaturalist_API:194 |
| animals | aquatic | *Oreochromis niloticus* | Nile Tilapia | 400 | 264 | 0 | 0 | **200** | 12/12 | GBIF:23, iNaturalist_API:177 |
| animals | aquatic | *Ocypode ceratophthalmus* | Horned Ghost Crab | 343 | 186 | 4 | 0 | **182** | 12/12 | GBIF:39, iNaturalist_API:143 |
| animals | aquatic | *Etroplus suratensis* | Pearlspot | 286 | 127 | 14 | 0 | **112** | 11/12 | GBIF:8, iNaturalist_API:104 |
| animals | reptiles | *Calotes versicolor* | Oriental Garden Lizard | 400 | 355 | 0 | 0 | **200** | 12/12 | GBIF:6, iNaturalist_API:194 |
| animals | reptiles | *Calotes calotes* | Common Green Forest Lizard | 218 | 179 | 0 | 0 | **179** | 12/12 | GBIF:161, iNaturalist_API:18 |
| animals | reptiles | *Varanus bengalensis* | Bengal Monitor | 400 | 206 | 0 | 0 | **200** | 12/12 | GBIF:6, iNaturalist_API:194 |
| animals | amphibians | *Duttaphrynus melanostictus* | Common Indian Toad | 400 | 335 | 0 | 0 | **200** | 12/12 | GBIF:6, iNaturalist_API:194 |
| animals | amphibians | *Hoplobatrachus tigerinus* | Indian Bullfrog | 400 | 276 | 0 | 0 | **200** | 12/12 | GBIF:6, iNaturalist_API:194 |
| animals | amphibians | *Euphlyctis cyanophlyctis* | Indian Skipper Frog | 384 | 223 | 2 | 0 | **200** | 12/12 | GBIF:37, iNaturalist_API:163 |
| plants | trees | *Mallotus philippensis* | Kamala Tree | 400 | 269 | 22 | 0 | **200** | 12/35 | GBIF:47, iNaturalist_API:153 |
| plants | shrubs | *Calotropis gigantea* | Giant Milkweed | 400 | 315 | 0 | 0 | **200** | 12/12 | GBIF:15, iNaturalist_API:185 |
| plants | flowers | *Hibiscus rosa-sinensis* | Chinese Hibiscus | 200 | 197 | 2 | 0 | **195** | 6/9 | GBIF:195 |
| plants | herbs | *Asystasia gangetica* | Coromandel | 400 | 230 | 0 | 0 | **200** | 12/12 | GBIF:30, iNaturalist_API:170 |

## Quality & Licensing Verification

- **iNaturalist `square` thumbnails in selected:** **0** (target: 0)
- **`PRESERVED_SPECIMEN` records in selected:** **0** (target: 0)
- **`CC-BY` / `CC-BY-SA` missing required attribution in selected:** **0** (target: 0)
- **`CC0` without attribution in selected (legally permitted):** 0
- **Missing dimensions in API metadata (GBIF):** 731

## Per-Source Storage Estimate (Measured via HTTP HEAD)

| Source | Selected Count | HEAD Samples | Avg Size (KB) | Est. Total (MB) |
|---|---:|---:|---:|---:|
| `GBIF` | 731 | 131 | 1522.4 | 1086.8 |
| `iNaturalist_API` | 3,537 | 126 | 429.7 | 1484.3 |

**Estimated combined download size (measured per-source averages):** **2571.12 MB (~2.51 GB)**

## Next Step

Awaiting explicit user approval before downloading any images in Phase 3 – Step 2.