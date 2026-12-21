# Phase 5E — AOI-Clipped Habitat Acquisition & Camera-Trap Intake Report

- **Environment:** Project-local `.venv` — `rasterio 1.5.2` (`GDAL 3.12.2`), local roundtrip: `True`
- **Combined clipped GeoTIFF size:** **`7.6454 MB`** (`<= 50.00 MB` budget: `True`)
- **Clipped GeoTIFFs acquired:** **`4`** (remote HTTP range-request COG windowed reads — zero full-tile downloads!)
- **Resampling / reprojection / reclassification:** **`none`** (native values, CRS, resolution, transform, and NoData preserved)
- **CDLA / videos downloaded:** **`0 / 0`**

## Clipped Habitat Outputs
| Dataset ID | AOI | File | Dims | MB | CRS | Dtype | Values |
|---|---|---|---|---:|---|---|---|
| `HAB_ESA_WC10_N09E075` | `AOI_NILGIRIS_CORE` | `esa_worldcover_10m_2021_aoi_nilgiris_core.tif` | 8400×7800 | 2.6468 | `EPSG:4326` | `uint8` | min=10, max=80, uniq=7 |
| `HAB_ESA_WC10_N09E075` | `AOI_ANAMALAI_VALPARAI_CORE` | `esa_worldcover_10m_2021_aoi_anamalai_valparai_core.tif` | 5400×4200 | 0.6951 | `EPSG:4326` | `uint8` | min=10, max=90, uniq=8 |
| `HAB_HANSEN_TREECOVER2000_20N_070E` | `AOI_NILGIRIS_CORE` | `hansen_gfc_2023_treecover2000_aoi_nilgiris_core.tif` | 2800×2600 | 3.1066 | `EPSG:4326` | `uint8` | min=0, max=100, uniq=101 |
| `HAB_HANSEN_TREECOVER2000_20N_070E` | `AOI_ANAMALAI_VALPARAI_CORE` | `hansen_gfc_2023_treecover2000_aoi_anamalai_valparai_core.tif` | 1800×1400 | 1.1969 | `EPSG:4326` | `uint8` | min=0, max=100, uniq=101 |

## Wildlife Insights Intake Preparation
- Intake directory ready: `datasets/phase5e/camera_trap/incoming/` (`0` packages received yet).
- Documentation: [phase5e_camera_trap_intake_readme.md](phase5e_camera_trap_intake_readme.md).
- Policy: accept **only** individually verified `CC0`, `CC-BY`, or `CC-BY-SA` projects (both images and metadata).
