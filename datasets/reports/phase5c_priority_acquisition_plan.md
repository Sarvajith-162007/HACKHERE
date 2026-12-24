# Phase 5C — Priority Acquisition Plan (Pre-Flight Only — Awaiting Approval)

> **No files were downloaded in Phase 5C.** Disk space available: ~`44.33 GB` free.

## 1. Camera-Trap Images Decision Options
1. **Strict `CC0` / `CC-BY` / `CC-BY-SA` path (no CDLA):**
   - Request access to **`Sinharaja Camera Trapping Dataset` (`10.5281/zenodo.15511660`, `CC-BY 4.0`, Sri Lanka)** — currently `restricted`.
   - Create a free **`Wildlife Insights`** account (`app.wildlifeinsights.org`), filter `country=India` & **strictly `CC0` / `CC-BY 4.0`** projects, and export a small batch.
   - Inspect **`Snapshot Japan 2023` (`GBIF 10.15468/y4erss`, `CC-BY 4.0`)** Camtrap DP archive to confirm linked image URLs & media licences.
2. **Fastest path for genuine day/night/IR/empty camera-trap images (requires explicit `CDLA-Permissive-1.0` approval):**
   - Select a small JSON-filtered subset (**~500–1,000 images, ~200–400 MB**) from **`Caltech Camera Traps`** (JSON already cached!) or **`WCS Camera Traps`** — includes **day, night, IR, empty negatives, `location` & `seq_id`** for leak-free splitting.

## 2. Habitat & Surface-Water Batch (100% Approved `CC-BY 4.0` / EU Open Data)
- **Tier A — Nilgiris & Southern WG Priority (`~156.9 MB`):**
  - `HAB_ESA_WC10_N09E075` (**`72.09 MB`**, 10m land cover covering Ooty/Nilgiris/Wayanad/Silent Valley, `CC-BY 4.0`).
  - `HAB_JRC_GSW_OCCURRENCE_70E_20N` (**`46.87 MB`**) + `HAB_JRC_GSW_SEASONALITY_70E_20N` (**`24.65 MB`**) + `HAB_ESA_WC10_N12E072` (**`10.96 MB`**) — or range-clip via COG!
- **Tier B — Western Ghats Baseline Completeness (`~210–350 MB`):**
  - `HAB_HANSEN_TREECOVER2000_20N_070E` (**`139.92 MB`**, `CC-BY 4.0`) — unlocks true forest-loss % calculations over Phase 5B `lossyear`.
  - `HAB_HANSEN_DATAMASK_20N_070E` (**`25.90 MB`**) + `HAB_HANSEN_TREECOVER2000_10N_070E` (**`38.14 MB`**).
  - `HAB_RESOLVE_ECOREGIONS_2017` (**`142.33 MB`**, `CC-BY 4.0`) — official WG biome polygons.
- **Full tile totals (for reference):** `ESA WorldCover 10m` (7 WG tiles) = **`540.41 MB`** | `JRC GSW` (4 layers × 2 tiles) = **`201.61 MB`** | `Hansen` remaining (4 layers) = **`222.79 MB`**.
- **Do NOT acquire without sign-off:** `HAB_HYDROSHEDS_BASINS_AS` (`12.28 MB`, custom licence), `HAB_WDPA_PROTECTED_PLANET` (non-commercial), `HAB_CGLS_LC100_2019` (`1.60 GB`, superseded by 10m ESA WorldCover).
