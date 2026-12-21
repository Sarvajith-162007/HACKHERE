# Phase 5D — Controlled Camera-Trap & Habitat Acquisition Report

- **Total new data downloaded:** **`46.8666 MB`** (`<= 50.00 MB` budget: `True`)
- **Valid files acquired:** `1` | **Exact duplicates:** `0` | **Access blockers logged:** `2`
- **Raw camera-trap images / `CDLA` / videos downloaded:** `0 / 0 / 0`
- **Installed GIS clipping libs:** `{'rasterio': False, 'osgeo': False, 'tifffile': False, 'pyproj': False, 'shapely': False}`

## Acquired Files
| Dataset ID | Category | File | MB | Geographic Label | Licence |
|---|---|---|---:|---|---|
| `HAB_JRC_GSW_OCCURRENCE_70E_20N` | `water` | `occurrence_70E_20Nv1_4_2021.tif` | 46.8666 | Western Ghats tile 70E_20N (10–20N, 70–80E) | Copernicus / EU Open Data (CC-BY 4.0 equivalent) |

## Camera-Trap Gap & Required User Actions
- **`CT_WILDLIFE_INSIGHTS_PUBLIC`:** HTTP 401 Unauthorized — account login required via https://app.wildlifeinsights.org/
- **`CT_GBIF_SNAPSHOT_JAPAN_2023` (Japan — separate from India):** Camtrap DP inspection: `deployments=0`, `observations=0`, `media_rows=0`, `media_with_http_url=0`.
- **`CT_LILA_ALL_7_SETS`:** Strictly held on hold (`CDLA-Permissive-1.0` not approved).

## Habitat Layers Held (Not Downloaded)
- **`HAB_ESA_WC10_N09E075` (`72.09 MB`, `CC-BY 4.0`):** Exceeds 50 MB cap; `rasterio`/GDAL not installed for native COG range-clipping.
- **`HAB_HANSEN_TREECOVER2000_20N_070E` (`139.92 MB`, `CC-BY 4.0`):** Exceeds 50 MB cap; `rasterio`/GDAL not installed for native COG range-clipping.
