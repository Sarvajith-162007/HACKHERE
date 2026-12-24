# Phase 5C — Camera-Trap Discovery & Habitat Data Pre-Flight Report

> **Mode:** Metadata-only pre-flight (`0` camera-trap archives or habitat rasters downloaded; all Phase 1–5B assets untouched).

## 1. Headline Counts
- **Total entries catalogued:** **`39`** (`16` camera-trap entries + `23` habitat/surface-water layers)
- **Camera-trap decisions:** `{'Approved for a future controlled download': 1, 'Requires authentication': 3, 'Requires explicit licence approval': 7, 'Duplicate or overlapping': 2, 'Unsuitable': 3}`
- **Habitat/water decisions:** `{'Approved for a future controlled download': 15, 'Too large for current acquisition limits': 6, 'Requires explicit licence approval': 1, 'Unsuitable': 1}`

## 2. Camera-Trap Reality Check (Key Finding)
- **Zero public, unauthenticated, Western Ghats raw camera-trap *image* datasets under literal `CC0`/`CC-BY`/`CC-BY-SA` were verified.**
- **`CT_GBIF_SNAPSHOT_JAPAN_2023`** (`CC-BY 4.0`, Camtrap DP) is approved for media-URL inspection, though it covers Japan rather than India.
- **`CT_WILDLIFE_INSIGHTS_PUBLIC`** supports `CC0`/`CC-BY` per project (best Indian lead), **but requires a free account**.
- **`CT_ZENODO_SINHARAJA_SL`** (`CC-BY 4.0`, Sri Lanka rainforest) is **`restricted` (`0` public files)**.
- **ALL 7 catalogued `LILA Science` camera-trap image sets** (`Caltech`, `WCS`, `Snapshot Serengeti`, `Wellington`, `Island Conservation`, `Missouri`, `Desert Lion`) use **`CDLA-Permissive-1.0`** — open & commercial-safe with day/night/IR/empty negatives, **held pending explicit user licence approval**.
- **`CT_GBIF_WII_RAJAJI`** & **`CT_GBIF_WCS_CAMBODIA`**: **`CC-BY-NC 4.0`** (excluded). **`168` GBIF WG `MACHINE_OBSERVATION` hits**: rejected (164 NC parents; 22 CC-BY-SA/CC0 are audio spectrograms).

## 3. Verified Habitat & Surface-Water Tile Sizes (Live HTTP `HEAD`)
- **`ESA WorldCover 10m` v200 (2021, `CC-BY 4.0`, 7 WG tiles, COG range-request capable):** **`540.41 MB`** total (`N09E075` Nilgiris/Ooty = `72.09 MB`, `N12E072` = `10.96 MB`, `N06E075` = `13.81 MB`).
- **`JRC Global Surface Water v1.4` (`1984–2021`, EU Open Data / `CC-BY 4.0` equiv., `occurrence`/`seasonality`/`recurrence`/`transitions` × 2 tiles):** **`201.61 MB`** total (`occurrence_70E_20N` = `46.87 MB`, `seasonality_70E_20N` = `24.65 MB`).
- **`Hansen GFC 2023 v1.11` remaining (`treecover2000` + `datamask` × 2 tiles, `CC-BY 4.0`):** **`222.79 MB`** (`treecover2000_20N_070E` = `139.92 MB` — adds baseline 2000 canopy-cover % beyond Phase 5B `lossyear`/`gain`).
- **`RESOLVE Ecoregions 2017` (`CC-BY 4.0`):** **`142.33 MB`** ZIP.
- **`Copernicus CGLS LC100 v3.0.1` (`CC-BY 4.0`):** **`1633.97 MB`** (skip — superseded by 10m ESA WorldCover).
- **`HydroSHEDS HydroBASINS` (`12.28 MB`):** custom licence — held. **`WDPA`:** non-commercial — unsuitable.

## 4. Next Step (Awaiting User Approval)
See [phase5c_priority_acquisition_plan.md](phase5c_priority_acquisition_plan.md) to approve Phase 5D downloads (`CDLA-Permissive-1.0` decision + habitat tile budget).
