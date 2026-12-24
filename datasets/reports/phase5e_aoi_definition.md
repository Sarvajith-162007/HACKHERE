# Phase 5E — Western Ghats Area of Interest (AOI) Definition

> **Transparency Notice:** Official legal protected-area boundary shapefiles (`WDPA / Protected Planet`) are restricted to **non-commercial use** and are excluded under our licensing policy. The polygons below are **explicitly documented analytical study polygons** saved in [phase5e_wg_nilgiris_aoi.geojson](../phase5e/metadata/phase5e_wg_nilgiris_aoi.geojson) and anchored on our verified Phase 5A & 5B Western Ghats ecological sites — they are **not** official MoEFCC/WDPA legal park boundaries.

## 1. Coordinate Reference System & Source Basis
- **CRS:** `EPSG:4326` (WGS 84 geographic coordinates, lon/lat order)
- **Anchor sources:**
  - Verified Phase 5B `NASA POWER` station coordinates (`datasets/phase5b/metadata/phase5b_aoi_and_stations.json`)
  - Verified Phase 5A `GBIF` Western Ghats study sites (`Manar Estate Southern Nilgiris`, `Valparai Plateau`)
  - Tile intersection constraint: both priority tiles overlap over `75°–78°E, 10°–12°N` (`ESA WorldCover N09E075`: `75–78°E, 9–12°N`; `Hansen GFC 20N_070E`: `70–80°E, 10–20°N`).

## 2. Defined Study Polygons

| AOI ID | Subregion | Bounds (WGS 84: W, S, E, N) | Approx. Size | Priority Sites Enclosed |
|---|---|---|---|---|
| `AOI_NILGIRIS_CORE` | Nilgiris / Southern WG | `76.25, 11.10, 76.95, 11.75` | `~76 km × 72 km` | Ooty (`11.406°N, 76.695°E`), Mudumalai (`11.585°N, 76.535°E`), Wayanad (`11.666°N, 76.265°E`), Manar Estate (`11.270°N, 76.820°E`), Silent Valley (`11.106°N, 76.445°E`) |
| `AOI_ANAMALAI_VALPARAI_CORE` | Southern WG | `76.70, 10.20, 77.15, 10.55` | `~49 km × 39 km` | Valparai Plateau (`10.326°N, 76.951°E` — Phase 5A NCF seed-predation site) |

## 3. Clipping Method
- Remote Cloud Optimized GeoTIFF (COG) **HTTP range-request windowed reading** via `rasterio` (`GDAL /vsicurl/`) using exact pixel windows aligned to each polygon's bounds (`rasterio.windows.from_bounds` rounded strictly to native pixel grid).
- **Zero resampling**, **zero reprojection**, **zero reclassification**: native pixel values, spatial resolution (`10 m` ESA WorldCover; `~30 m` Hansen `treecover2000`), `EPSG:4326` CRS, native affine transform (shifted to the clipped window origin), and `nodata` metadata are preserved verbatim.
- Outputs written with lossless `DEFLATE` compression and tiling inside `datasets/phase5e/habitat/`.

## 4. Known Limitations
- These two polygons cover the **core Nilgiris & Anamalai–Valparai priority clusters** rather than the entire 1,600 km Western Ghats escarpment (full WG requires 7 `ESA WorldCover` tiles = `540.41 MB`).
- Not legal protected-area boundaries — do not use for legal boundary enforcement.
