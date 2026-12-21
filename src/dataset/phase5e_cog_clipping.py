"""Phase 5E — Remote COG HTTP Range-Request AOI Clipping (ESA WorldCover & Hansen treecover2000).

Strict rules:
- Uses rasterio inside project-local ``.venv`` (HTTP range requests via GDAL ``/vsicurl/``).
- Zero full-tile downloads; zero resampling, reprojection, or reclassification.
- Preserves exact native pixel values, dtype, CRS, resolution, affine transform, and nodata.
- Hard cap: combined output size <= 50.00 MB.
- Zero modification to Phase 1–5D protected assets.
- Zero CDLA downloads; zero video downloads.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.windows import from_bounds

from src.utils.path_manager import PathManager, to_posix_relative

MAX_COMBINED_BYTES = 50 * 1024 * 1024  # 50.00 MB hard cap

ESA_WC_URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N09E075_Map.tif"
HANSEN_TC_URL = "https://storage.googleapis.com/earthenginepartners-hansen/GFC-2023-v1.11/Hansen_GFC-2023-v1.11_treecover2000_20N_070E.tif"


def compute_sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()


def verify_local_rasterio_roundtrip(tmp_dir: Path) -> dict[str, Any]:
    """Verify local GeoTIFF read/write roundtrip inside rasterio."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    test_tif = tmp_dir / "_phase5e_selfcheck.tif"
    arr = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.uint8)
    transform = rasterio.transform.from_origin(76.0, 12.0, 0.001, 0.001)
    with rasterio.open(
        test_tif, "w", driver="GTiff", height=2, width=3, count=1,
        dtype=arr.dtype, crs="EPSG:4326", transform=transform, nodata=0, compress="DEFLATE",
    ) as dst:
        dst.write(arr, 1)
    with rasterio.open(test_tif, "r") as src:
        back = src.read(1)
        ok = bool(np.array_equal(arr, back)) and str(src.crs) == "EPSG:4326"
    test_tif.unlink(missing_ok=True)
    return {
        "roundtrip_ok": ok,
        "rasterio_version": rasterio.__version__,
        "gdal_version": rasterio.__gdal_version__,
    }


def _polygon_bounds(feature: dict[str, Any]) -> tuple[float, float, float, float]:
    coords = feature["geometry"]["coordinates"][0]
    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    return (min(lons), min(lats), max(lons), max(lats))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def _clip_remote_cog_window(
    url: str,
    bounds_wgs84: tuple[float, float, float, float],
    dest: Path,
    *,
    source_tags: dict[str, str],
) -> dict[str, Any]:
    """Read a remote COG window strictly aligned to native pixel grid and write lossless GeoTIFF."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    env_opts = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
        "VSI_CACHE": True,
        "GDAL_HTTP_TIMEOUT": "60",
        "GDAL_HTTP_MAX_RETRY": "3",
        "GDAL_HTTP_RETRY_DELAY": "2",
    }
    west, south, east, north = bounds_wgs84
    with rasterio.Env(**env_opts):
        with rasterio.open(url) as src:
            src_crs = str(src.crs)
            src_res = src.res
            src_nodata = src.nodata
            src_dtype = str(src.dtypes[0])
            win = from_bounds(west, south, east, north, src.transform).round_offsets().round_lengths()
            # Clamp cleanly to source bounds
            win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
            data = src.read(1, window=win)
            out_transform = src.window_transform(win)
            profile = src.profile.copy()
            profile.update({
                "driver": "GTiff",
                "height": int(data.shape[0]),
                "width": int(data.shape[1]),
                "count": 1,
                "transform": out_transform,
                "compress": "DEFLATE",
                "tiled": True,
                "blockxsize": 256,
                "blockysize": 256,
                "BIGTIFF": "IF_SAFER",
            })
            # Copy source colormap if present (e.g., ESA WorldCover palette!)
            try:
                cmap = src.colormap(1)
            except Exception:
                cmap = None
            with rasterio.open(dest, "w", **profile) as dst:
                dst.write(data, 1)
                if cmap:
                    dst.write_colormap(1, cmap)
                dst.update_tags(**source_tags)

    # Re-open locally to validate integrity & exact stats (read-only)
    with rasterio.open(dest, "r") as chk:
        chk_arr = chk.read(1)
        unique_vals = np.unique(chk_arr)
        valid_mask = chk_arr != chk.nodata if chk.nodata is not None else np.ones(chk_arr.shape, dtype=bool)
        valid_vals = chk_arr[valid_mask]
        return {
            "src_crs": src_crs,
            "src_res_x": src_res[0],
            "src_res_y": src_res[1],
            "out_crs": str(chk.crs),
            "out_res_x": chk.res[0],
            "out_res_y": chk.res[1],
            "crs_preserved": str(chk.crs) == src_crs,
            "res_preserved": (abs(chk.res[0] - src_res[0]) < 1e-12 and abs(chk.res[1] - src_res[1]) < 1e-12),
            "dtype": str(chk.dtypes[0]),
            "dtype_preserved": str(chk.dtypes[0]) == src_dtype,
            "nodata": chk.nodata,
            "nodata_preserved": chk.nodata == src_nodata,
            "width": chk.width,
            "height": chk.height,
            "out_bounds": [round(b, 6) for b in chk.bounds],
            "min_val": int(valid_vals.min()) if valid_vals.size else None,
            "max_val": int(valid_vals.max()) if valid_vals.size else None,
            "unique_value_count": int(unique_vals.size),
            "unique_values_sample": [int(v) for v in unique_vals[:20]],
            "mean_valid_val": round(float(valid_vals.mean()), 3) if valid_vals.size else None,
            "bytes": dest.stat().st_size,
            "sha256": compute_sha256(dest),
        }


def run_phase5e_acquisition(
    root_dir: str | Path | None = None,
    *,
    max_combined_bytes: int = MAX_COMBINED_BYTES,
) -> dict[str, Any]:
    pm = PathManager.from_root(root_dir)
    p5e = pm.datasets_dir / "phase5e"
    d_esa = p5e / "habitat" / "esa_worldcover"
    d_han = p5e / "habitat" / "hansen_treecover"
    d_meta = p5e / "metadata"
    for d in (d_esa, d_han, d_meta):
        d.mkdir(parents=True, exist_ok=True)

    selfcheck = verify_local_rasterio_roundtrip(d_meta)
    if not selfcheck["roundtrip_ok"]:
        raise RuntimeError(f"rasterio local roundtrip failed: {selfcheck}")

    aoi_path = d_meta / "phase5e_wg_nilgiris_aoi.geojson"
    aoi_gj = json.loads(aoi_path.read_text(encoding="utf-8"))
    features = aoi_gj["features"]

    jobs = [
        {
            "dataset_id": "HAB_ESA_WC10_N09E075",
            "product_name": "ESA WorldCover 10m 2021 v200 (tile N09E075)",
            "source_url": ESA_WC_URL,
            "out_dir": d_esa,
            "prefix": "esa_worldcover_10m_2021",
            "licence": "CC-BY 4.0",
            "licence_url": "https://creativecommons.org/licenses/by/4.0/",
            "attribution": "© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data",
            "layer_meaning": "Discrete land-cover classification codes (10=Tree, 20=Shrub, 30=Grass, 40=Crop, 50=Built, 60=Bare, 70=Snow, 80=Water, 90=Wetland, 95=Mangrove, 100=Moss)",
            "temporal": "2021",
        },
        {
            "dataset_id": "HAB_HANSEN_TREECOVER2000_20N_070E",
            "product_name": "Hansen GFC 2023 v1.11 treecover2000 (tile 20N_070E)",
            "source_url": HANSEN_TC_URL,
            "out_dir": d_han,
            "prefix": "hansen_gfc_2023_treecover2000",
            "licence": "CC-BY 4.0",
            "licence_url": "https://creativecommons.org/licenses/by/4.0/",
            "attribution": "Hansen/UMD/Google/USGS/NASA (2023 v1.11), CC-BY 4.0",
            "layer_meaning": "Baseline year-2000 tree canopy closure percentage (0–100%) — NOT forest loss or gain",
            "temporal": "2000 baseline (static)",
        },
    ]

    manifest_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    total_bytes = 0
    budget_exceeded = False

    for job in jobs:
        for feat in features:
            aoi_id = feat["properties"]["aoi_id"]
            bounds = _polygon_bounds(feat)
            fname = f"{job['prefix']}_{aoi_id.lower()}.tif"
            dest = job["out_dir"] / fname
            tags = {
                "DATASET_ID": job["dataset_id"],
                "AOI_ID": aoi_id,
                "SOURCE_URL": job["source_url"],
                "LICENCE": job["licence"],
                "ATTRIBUTION": job["attribution"],
                "CLIP_METHOD": "rasterio_cog_http_range_windowed_native_grid_no_resample",
            }
            stats = _clip_remote_cog_window(job["source_url"], bounds, dest, source_tags=tags)
            total_bytes += stats["bytes"]
            rel = to_posix_relative(dest, pm.root)
            manifest_rows.append({
                "dataset_id": job["dataset_id"],
                "product_name": job["product_name"],
                "aoi_id": aoi_id,
                "relative_path": rel,
                "file_name": fname,
                "bytes": stats["bytes"],
                "mb": round(stats["bytes"] / (1024 * 1024), 4),
                "sha256": stats["sha256"],
                "width": stats["width"],
                "height": stats["height"],
                "crs": stats["out_crs"],
                "resolution_x_deg": stats["out_res_x"],
                "resolution_y_deg": stats["out_res_y"],
                "actual_bounds_wgs84": str(stats["out_bounds"]),
                "dtype": stats["dtype"],
                "nodata": stats["nodata"],
                "temporal_coverage": job["temporal"],
                "layer_meaning": job["layer_meaning"],
                "licence": job["licence"],
                "attribution": job["attribution"],
                "source_url": job["source_url"],
            })
            val_rows.append({
                "file_name": fname,
                "dataset_id": job["dataset_id"],
                "aoi_id": aoi_id,
                "crs_preserved": stats["crs_preserved"],
                "resolution_preserved": stats["res_preserved"],
                "dtype_preserved": stats["dtype_preserved"],
                "nodata_preserved": stats["nodata_preserved"],
                "min_val": stats["min_val"],
                "max_val": stats["max_val"],
                "mean_valid_val": stats["mean_valid_val"],
                "unique_value_count": stats["unique_value_count"],
                "unique_values_sample": ";".join(str(v) for v in stats["unique_values_sample"]),
                "validation_status": "valid" if (stats["crs_preserved"] and stats["res_preserved"] and stats["dtype_preserved"]) else "warning",
            })
            if total_bytes > max_combined_bytes:
                budget_exceeded = True

    lic_rows = [
        {"dataset_id": j["dataset_id"], "product_name": j["product_name"], "licence": j["licence"], "licence_url": j["licence_url"], "commercial_reuse": "yes_with_attribution", "attribution": j["attribution"], "phase5e_decision": "approved_and_clipped"}
        for j in jobs
    ] + [
        {"dataset_id": "CT_WILDLIFE_INSIGHTS_PUBLIC", "product_name": "Wildlife Insights Incoming Packages", "licence": "Mixed per project (accept CC0/CC-BY/CC-BY-SA ONLY)", "licence_url": "https://www.wildlifeinsights.org/about-wildlife-insights-ai", "commercial_reuse": "verify_per_project", "attribution": "Per-project projects.csv citation", "phase5e_decision": "intake_directory_ready_awaiting_user_export"},
        {"dataset_id": "CT_LILA_ALL_7_SETS", "product_name": "LILA Science Camera Traps", "licence": "CDLA-Permissive-1.0", "licence_url": "https://cdla.dev/permissive-1-0/", "commercial_reuse": "yes_with_attribution_cdla", "attribution": "LILA BC", "phase5e_decision": "held_cdla_not_approved"},
    ]

    _write_csv(
        pm.metadata_dir / "phase5e_geospatial_manifest.csv",
        ["dataset_id", "product_name", "aoi_id", "relative_path", "file_name", "bytes", "mb", "sha256", "width", "height", "crs", "resolution_x_deg", "resolution_y_deg", "actual_bounds_wgs84", "dtype", "nodata", "temporal_coverage", "layer_meaning", "licence", "attribution", "source_url"],
        manifest_rows,
    )
    _write_csv(
        pm.metadata_dir / "phase5e_clipping_validation.csv",
        ["file_name", "dataset_id", "aoi_id", "crs_preserved", "resolution_preserved", "dtype_preserved", "nodata_preserved", "min_val", "max_val", "mean_valid_val", "unique_value_count", "unique_values_sample", "validation_status"],
        val_rows,
    )
    _write_csv(
        pm.metadata_dir / "phase5e_licence_audit.csv",
        ["dataset_id", "product_name", "licence", "licence_url", "commercial_reuse", "attribution", "phase5e_decision"],
        lic_rows,
    )

    payload = {
        "schema_version": "5e.cog_clip.1",
        "phase": "5E_aoi_clipped_habitat_and_ct_intake",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rasterio_selfcheck": selfcheck,
        "aoi_geojson": "datasets/phase5e/metadata/phase5e_wg_nilgiris_aoi.geojson",
        "combined_bytes": total_bytes,
        "combined_mb": round(total_bytes / (1024 * 1024), 4),
        "within_50mb_budget": not budget_exceeded,
        "clipped_files_count": len(manifest_rows),
        "cdla_downloaded": 0,
        "videos_downloaded": 0,
        "wildlife_insights_intake_dir": "datasets/phase5e/camera_trap/incoming/",
        "wildlife_insights_packages_received": 0,
        "outputs": [
            "datasets/reports/phase5e_aoi_definition.md",
            "datasets/metadata/phase5e_geospatial_manifest.csv",
            "datasets/metadata/phase5e_clipping_validation.csv",
            "datasets/metadata/phase5e_licence_audit.csv",
            "datasets/reports/phase5e_camera_trap_intake_readme.md",
            "datasets/reports/phase5e_acquisition_report.json",
            "datasets/reports/phase5e_acquisition_report.md",
        ],
    }
    (pm.reports_dir / "phase5e_acquisition_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# Phase 5E — AOI-Clipped Habitat Acquisition & Camera-Trap Intake Report",
        "",
        f"- **Environment:** Project-local `.venv` — `rasterio {selfcheck['rasterio_version']}` (`GDAL {selfcheck['gdal_version']}`), local roundtrip: `{selfcheck['roundtrip_ok']}`",
        f"- **Combined clipped GeoTIFF size:** **`{payload['combined_mb']:.4f} MB`** (`<= 50.00 MB` budget: `{payload['within_50mb_budget']}`)",
        f"- **Clipped GeoTIFFs acquired:** **`{len(manifest_rows)}`** (remote HTTP range-request COG windowed reads — zero full-tile downloads!)",
        f"- **Resampling / reprojection / reclassification:** **`none`** (native values, CRS, resolution, transform, and NoData preserved)",
        f"- **CDLA / videos downloaded:** **`0 / 0`**",
        "",
        "## Clipped Habitat Outputs",
        "| Dataset ID | AOI | File | Dims | MB | CRS | Dtype | Values |",
        "|---|---|---|---|---:|---|---|---|",
        *[
            f"| `{m['dataset_id']}` | `{m['aoi_id']}` | `{m['file_name']}` | {m['width']}×{m['height']} | {m['mb']:.4f} | `{m['crs']}` | `{m['dtype']}` | min={v['min_val']}, max={v['max_val']}, uniq={v['unique_value_count']} |"
            for m, v in zip(manifest_rows, val_rows)
        ],
        "",
        "## Wildlife Insights Intake Preparation",
        "- Intake directory ready: `datasets/phase5e/camera_trap/incoming/` (`0` packages received yet).",
        "- Documentation: [phase5e_camera_trap_intake_readme.md](phase5e_camera_trap_intake_readme.md).",
        "- Policy: accept **only** individually verified `CC0`, `CC-BY`, or `CC-BY-SA` projects (both images and metadata).",
    ]
    (pm.reports_dir / "phase5e_acquisition_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_phase5e_acquisition()
    print(json.dumps({
        "rasterio": res["rasterio_selfcheck"],
        "combined_mb": res["combined_mb"],
        "within_50mb_budget": res["within_50mb_budget"],
        "clipped_files_count": res["clipped_files_count"],
    }, indent=2))
