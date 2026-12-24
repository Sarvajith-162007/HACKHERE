# Phase 5B — Western Ghats Geospatial & Environmental Acquisition Report

- **Total batch size:** **`41.813 MB`** (`<= 50.00 MB` budget: `True`)
- **Valid files acquired:** `10` | **Failures logged:** `0` | **Exact duplicates:** `0`
- **Category file counts:** `{'terrain': 2, 'forest_habitat': 2, 'environmental': 6}`
- **NASA POWER stations:** `16/16` (`1040` station-month rows, `2020-01` to `2024-12`)
- **Videos / CDLA / preprocessing:** `0 / 0 / none`

## Acquired Files
| Dataset ID | Category | Format | MB | CRS | Resolution | Licence |
|---|---|---|---:|---|---|---|
| `DS_COP_DEM_GLO90_N11E076` | `terrain` | `tif` | 5.1137 | EPSG:4326 (horizontal); EGM2008 (vertical) | 3 arc-sec (~90 m) | Copernicus Open Access (CC-BY 4.0 equivalent) |
| `DS_COP_DEM_GLO90_N10E076` | `terrain` | `tif` | 5.1748 | EPSG:4326 (horizontal); EGM2008 (vertical) | 3 arc-sec (~90 m) | Copernicus Open Access (CC-BY 4.0 equivalent) |
| `DS_HANSEN_GFC_LOSSYEAR_20N070E` | `forest_habitat` | `tif` | 17.8615 | EPSG:4326 | 1 arc-sec (~30 m) | CC-BY 4.0 |
| `DS_HANSEN_GFC_GAIN_20N070E` | `forest_habitat` | `tif` | 13.0299 | EPSG:4326 | 1 arc-sec (~30 m) | CC-BY 4.0 |
| `DS_SOILGRIDS_PHH2O_NILGIRIS` | `environmental` | `tif` | 0.0363 | EPSG:4326 | ~250 m (0.0022 deg approx) | CC-BY 4.0 |
| `DS_SOILGRIDS_SOC_NILGIRIS` | `environmental` | `tif` | 0.1057 | EPSG:4326 | ~250 m (0.0022 deg approx) | CC-BY 4.0 |
| `DS_SOILGRIDS_CLAY_NILGIRIS` | `environmental` | `tif` | 0.0794 | EPSG:4326 | ~250 m (0.0022 deg approx) | CC-BY 4.0 |
| `DS_SOILGRIDS_SAND_NILGIRIS` | `environmental` | `tif` | 0.0770 | EPSG:4326 | ~250 m (0.0022 deg approx) | CC-BY 4.0 |
| `DS_NASA_POWER_WG_CLIMATE` | `environmental` | `csv` | 0.1239 | EPSG:4326 | 0.5° × 0.625° (MERRA-2) / 1° (SYN1DEG) | U.S. Government Public Domain (NASA ESDIS) |
| `DS_NASA_POWER_WG_CLIMATE` | `environmental` | `json` | 0.2105 | EPSG:4326 | 0.5° × 0.625° (MERRA-2) / 1° (SYN1DEG) | U.S. Government Public Domain (NASA ESDIS) |

## Oversized / Auth-Gated / Custom-Licence Sources Held (Not Downloaded)
- **`ESA WorldCover 10m` (`N09E075`, Southern WG):** `72.09 MB` (`CC-BY 4.0`) — exceeds 50 MB cap.
- **`Hansen GFC treecover2000` (`20N_070E`):** `139.92 MB` (`CC-BY 4.0`) — exceeds 50 MB cap.
- **`Copernicus DEM GLO-30` (`N11E076` / `N10E076`):** `42.13 MB` / `43.80 MB` — GLO-90 (~5 MB each) acquired instead.
- **`JRC Global Surface Water` (`occurrence_70E_20Nv1_4_2021.tif`):** `46.87 MB` (EU Open Data) — held for Phase 5C.
- **`CHIRPS v3.0` (`2024.07` global monthly):** `22.25 MB` (Public Domain) — held; NASA POWER covers 60 WG months.
- **`HydroSHEDS` `HydroBASINS` (`12.28 MB`) / `HydroRIVERS` (`86.32 MB`):** Custom `HydroSHEDS Licence Agreement` — held for explicit sign-off.
- **`OpenTopography SRTM`:** `HTTP 401` (API key required). **`ERA5 CDS`:** requires CDS account/API key.
- **`WorldClim v2.1` & `WDPA`:** non-commercial restrictions (excluded). **`CDLA-Permissive-1.0`:** kept on hold.
