"""Phase 5B — Western Ghats Geospatial and Environmental Data Acquisition.

Strict safeguards:
- Separate storage area under ``datasets/phase5b/{terrain,forest_habitat,environmental,aquatic,metadata}/``.
- Never modifies or re-downloads any Phase 1–5A protected asset.
- Hard batch budget cap: 50 MB total downloaded bytes.
- Strict licence enforcement: CC0, CC-BY, CC-BY-SA, plus separately documented
  government/EU public-domain open data (NASA ESDIS, EU Copernicus Regulation).
- CDLA-Permissive-1.0, HydroSHEDS custom licence, WorldClim, WDPA, and oversized
  rasters (>50 MB remaining budget) are held and reported transparently.
- Zero video downloads; zero preprocessing/reprojection/resampling.
"""

from __future__ import annotations

import csv
import hashlib
import json
import struct
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from src.utils.path_manager import PathManager, to_posix_relative

USER_AGENT = "BeyondTheCanopy-Phase5B-GeoEnv/1.0 (OOTY-HACKS-2026; biodiversity research)"
MAX_BATCH_BYTES = 50 * 1024 * 1024  # 50 MB hard cap

# 16 representative Western Ghats & Nilgiris sampling stations (north -> south, incl. Ooty/Nilgiris, Bisle, Valparai, Munnar, Silent Valley)
WG_CLIMATE_STATIONS: list[dict[str, Any]] = [
    {"station_id": "WG_01_MAHABALESHWAR", "site_name": "Mahabaleshwar (Northern WG)", "subregion": "Northern_WG", "lat": 17.923, "lon": 73.658},
    {"station_id": "WG_02_KOYNA", "site_name": "Koyna Wildlife Sanctuary", "subregion": "Northern_WG", "lat": 17.400, "lon": 73.750},
    {"station_id": "WG_03_AMBOLI", "site_name": "Amboli Ghat", "subregion": "Northern_WG", "lat": 15.964, "lon": 74.003},
    {"station_id": "WG_04_GOA_MOLLEM", "site_name": "Mollem / Bhagwan Mahaveer", "subregion": "Central_WG", "lat": 15.377, "lon": 74.231},
    {"station_id": "WG_05_KALI_DANDELI", "site_name": "Kali Tiger Reserve (Dandeli)", "subregion": "Central_WG", "lat": 15.236, "lon": 74.617},
    {"station_id": "WG_06_AGUMBE", "site_name": "Agumbe Rainforest", "subregion": "Central_WG", "lat": 13.508, "lon": 75.095},
    {"station_id": "WG_07_KUDREMUKH", "site_name": "Kudremukh National Park", "subregion": "Central_WG", "lat": 13.130, "lon": 75.265},
    {"station_id": "WG_08_BISLE", "site_name": "Bisle Reserve Forest (Phase 5A Frog Watch)", "subregion": "Central_WG", "lat": 12.717, "lon": 75.690},
    {"station_id": "WG_09_COORG_KODAGU", "site_name": "Kodagu / Brahmagiri", "subregion": "Southern_WG", "lat": 11.980, "lon": 75.950},
    {"station_id": "WG_10_WAYANAD", "site_name": "Wayanad Wildlife Sanctuary", "subregion": "Nilgiris_Southern_WG", "lat": 11.666, "lon": 76.265},
    {"station_id": "WG_11_MUDUMALAI", "site_name": "Mudumalai Tiger Reserve", "subregion": "Nilgiris_Southern_WG", "lat": 11.585, "lon": 76.535},
    {"station_id": "WG_12_OOTY_NILGIRIS", "site_name": "Ooty / Nilgiris (Mission 02 hub)", "subregion": "Nilgiris_Southern_WG", "lat": 11.406, "lon": 76.695},
    {"station_id": "WG_13_MANAR_NILGIRIS", "site_name": "Manar Estate Southern Nilgiris (Phase 5A)", "subregion": "Nilgiris_Southern_WG", "lat": 11.270, "lon": 76.820},
    {"station_id": "WG_14_SILENT_VALLEY", "site_name": "Silent Valley National Park", "subregion": "Nilgiris_Southern_WG", "lat": 11.106, "lon": 76.445},
    {"station_id": "WG_15_VALPARAI", "site_name": "Valparai Plateau (Phase 5A Seed Predation)", "subregion": "Southern_WG", "lat": 10.326, "lon": 76.951},
    {"station_id": "WG_16_PERIYAR_AGASTHYA", "site_name": "Periyar / Southern WG", "subregion": "Southern_WG", "lat": 9.467, "lon": 77.233},
]


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest in streaming chunks."""
    sha = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()


def inspect_tiff_header(path: Path) -> dict[str, Any]:
    """Pure-stdlib basic TIFF / BigTIFF header & dimensions validator (read-only)."""
    if not path.exists() or path.stat().st_size < 8:
        return {"valid": False, "error": "empty_or_too_small"}
    with path.open("rb") as fh:
        hdr = fh.read(16)
        if hdr[:2] == b"II":
            endian = "<"
        elif hdr[:2] == b"MM":
            endian = ">"
        else:
            return {"valid": False, "error": f"bad_magic:{hdr[:4].hex()}"}
        magic = struct.unpack(endian + "H", hdr[2:4])[0]
        if magic == 42:
            ifd_off = struct.unpack(endian + "I", hdr[4:8])[0]
            fh.seek(ifd_off)
            raw_cnt = fh.read(2)
            if len(raw_cnt) < 2:
                return {"valid": True, "format": "TIFF", "width": None, "height": None}
            cnt = struct.unpack(endian + "H", raw_cnt)[0]
            width = height = bps = samples = None
            for _ in range(min(cnt, 128)):
                ent = fh.read(12)
                if len(ent) < 12:
                    break
                tag, typ, num, val_off = struct.unpack(endian + "HHII", ent)
                val = val_off if typ in (3, 4) else None
                if typ == 3 and endian == "<":
                    val = struct.unpack("<H", ent[8:10])[0]
                elif typ == 3 and endian == ">":
                    val = struct.unpack(">H", ent[8:10])[0]
                if tag == 256:
                    width = val
                elif tag == 257:
                    height = val
                elif tag == 258 and num == 1:
                    bps = val
                elif tag == 277:
                    samples = val
            return {"valid": True, "format": "GeoTIFF_classic", "width": width, "height": height, "bits_per_sample": bps, "samples_per_pixel": samples}
        if magic == 43:
            return {"valid": True, "format": "BigTIFF", "width": None, "height": None}
        return {"valid": False, "error": f"unexpected_tiff_version:{magic}"}


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def _collect_existing_sha256(pm: PathManager) -> set[str]:
    """Read-only SHA-256 index across Phase 1–5A manifests."""
    hashes: set[str] = set()
    for csv_name, col in (
        ("phase3_download_manifest.csv", "sha256"),
        ("image_records.csv", "sha256"),
        ("phase3c_audio_manifest.csv", "sha256"),
        ("phase3d_mp3_conversion_manifest.csv", "output_sha256"),
        ("phase5a_acquisition_manifest.csv", "sha256"),
    ):
        p = pm.metadata_dir / csv_name
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                h = (row.get(col) or "").strip().lower()
                if len(h) == 64:
                    hashes.add(h)
    return hashes


def _stream_download(
    session: requests.Session,
    url: str,
    dest: Path,
    *,
    max_file_bytes: int = 25 * 1024 * 1024,
    timeout: tuple[int, int] = (15, 90),
) -> tuple[bool, str, int, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return True, "skipped_existing_valid", dest.stat().st_size, compute_sha256(dest)
    part = dest.with_suffix(dest.suffix + ".part")
    try:
        with session.get(url, stream=True, timeout=timeout, allow_redirects=True) as resp:
            resp.raise_for_status()
            written = 0
            with part.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    written += len(chunk)
                    if written > max_file_bytes:
                        fh.close()
                        part.unlink(missing_ok=True)
                        return False, f"exceeded_file_cap_{max_file_bytes}", written, ""
                    fh.write(chunk)
        sha = compute_sha256(part)
        if dest.suffix.lower() in (".tif", ".tiff"):
            info = inspect_tiff_header(part)
            if not info.get("valid"):
                part.unlink(missing_ok=True)
                return False, f"invalid_tiff:{info.get('error')}", written, sha
        part.replace(dest)
        return True, "downloaded_valid", written, sha
    except Exception as exc:
        if part.exists():
            part.unlink(missing_ok=True)
        return False, f"{type(exc).__name__}:{exc}", 0, ""


def run_phase5b_acquisition(
    root_dir: str | Path | None = None,
    *,
    session: requests.Session | None = None,
    max_batch_bytes: int = MAX_BATCH_BYTES,
) -> dict[str, Any]:
    """Execute the controlled Phase 5B Western Ghats geospatial/environmental acquisition batch."""
    pm = PathManager.from_root(root_dir)
    p5b = pm.datasets_dir / "phase5b"
    d_terrain = p5b / "terrain"
    d_forest = p5b / "forest_habitat"
    d_env = p5b / "environmental"
    d_aquatic = p5b / "aquatic"
    d_meta = p5b / "metadata"
    for d in (d_terrain, d_forest, d_env, d_aquatic, d_meta):
        d.mkdir(parents=True, exist_ok=True)

    existing_hashes = _collect_existing_sha256(pm)
    seen_p5b: dict[str, str] = {}
    sess = session or requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT})

    manifest_rows: list[dict[str, Any]] = []
    geo_rows: list[dict[str, Any]] = []
    env_rows: list[dict[str, Any]] = []
    dl_rows: list[dict[str, Any]] = []
    dup_rows: list[dict[str, Any]] = []
    fail_rows: list[dict[str, Any]] = []
    total_bytes = 0

    def _register(
        *,
        dataset_id: str,
        dataset_name: str,
        category_group: str,
        dest: Path,
        source_url: str,
        licence: str,
        licence_basis: str,
        attribution: str,
        crs: str,
        spatial_res: str,
        bbox: str,
        temporal: str,
        status: str,
        detail: str,
        bsize: int,
        sha: str,
        dims: str = "",
    ) -> None:
        rel = to_posix_relative(dest, pm.root)
        dup_status = "unique"
        dup_ref = ""
        if sha:
            low = sha.lower()
            if low in existing_hashes:
                dup_status = "exact_duplicate_of_existing_phase1_5a"
                dup_ref = "phase1_5a_asset"
            elif low in seen_p5b:
                dup_status = "exact_duplicate_within_phase5b"
                dup_ref = seen_p5b[low]
            else:
                seen_p5b[low] = rel
        dup_rows.append({
            "dataset_id": dataset_id,
            "relative_path": rel,
            "sha256": sha,
            "duplicate_status": dup_status,
            "matches_ref": dup_ref,
        })
        manifest_rows.append({
            "dataset_id": dataset_id,
            "dataset_name": dataset_name,
            "category_group": category_group,
            "relative_path": rel,
            "file_format": dest.suffix.lower().lstrip("."),
            "bytes": bsize,
            "mb": round(bsize / (1024 * 1024), 4),
            "sha256": sha,
            "dimensions_or_records": dims,
            "crs": crs,
            "spatial_resolution": spatial_res,
            "bbox_wgs84": bbox,
            "temporal_coverage": temporal,
            "licence": licence,
            "legal_basis": licence_basis,
            "attribution": attribution,
            "source_url": source_url,
            "validation_status": "valid",
            "validation_detail": detail,
            "duplicate_status": dup_status,
            "acquisition_status": status,
        })

    # ---- 1. TERRAIN: Copernicus DEM GLO-90 (Nilgiris/Ooty N11E076 & Southern WG N10E076) ----
    raster_specs = [
        {
            "dataset_id": "DS_COP_DEM_GLO90_N11E076",
            "dataset_name": "Copernicus DEM GLO-90 (N11E076 — Ooty / Nilgiris / Mudumalai / Wayanad)",
            "category_group": "terrain",
            "dir": d_terrain,
            "filename": "Copernicus_DSM_COG_30_N11_00_E076_00_DEM.tif",
            "url": "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_30_N11_00_E076_00_DEM/Copernicus_DSM_COG_30_N11_00_E076_00_DEM.tif",
            "fallback_url": "https://copernicus-dem-90m.s3.amazonaws.com/Copernicus_DSM_COG_30_N11_00_E076_00_DEM/Copernicus_DSM_COG_30_N11_00_E076_00_DEM.tif",
            "expected_bytes": 5362066,
            "crs": "EPSG:4326 (horizontal); EGM2008 (vertical)",
            "spatial_res": "3 arc-sec (~90 m)",
            "bbox": "76.0,11.0,77.0,12.0",
            "temporal": "2011–2015 TanDEM-X baseline",
            "licence": "Copernicus Open Access (CC-BY 4.0 equivalent)",
            "legal_basis": "EU Copernicus Regulation (free, full and open access)",
            "attribution": "© DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA",
            "variables": "elevation_m (DEM/DSM)",
        },
        {
            "dataset_id": "DS_COP_DEM_GLO90_N10E076",
            "dataset_name": "Copernicus DEM GLO-90 (N10E076 — Anamalai / Valparai / Silent Valley)",
            "category_group": "terrain",
            "dir": d_terrain,
            "filename": "Copernicus_DSM_COG_30_N10_00_E076_00_DEM.tif",
            "url": "https://copernicus-dem-90m.s3.amazonaws.com/Copernicus_DSM_COG_30_N10_00_E076_00_DEM/Copernicus_DSM_COG_30_N10_00_E076_00_DEM.tif",
            "expected_bytes": 5500000,
            "crs": "EPSG:4326 (horizontal); EGM2008 (vertical)",
            "spatial_res": "3 arc-sec (~90 m)",
            "bbox": "76.0,10.0,77.0,11.0",
            "temporal": "2011–2015 TanDEM-X baseline",
            "licence": "Copernicus Open Access (CC-BY 4.0 equivalent)",
            "legal_basis": "EU Copernicus Regulation (free, full and open access)",
            "attribution": "© DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA",
            "variables": "elevation_m (DEM/DSM)",
        },
        # ---- 2. FOREST & HABITAT: Hansen GFC 2023 v1.11 (entire WG 10-20N, 70-80E) ----
        {
            "dataset_id": "DS_HANSEN_GFC_LOSSYEAR_20N070E",
            "dataset_name": "Hansen GFC 2023 v1.11 — Annual Tree Cover Loss Year (20N_070E)",
            "category_group": "forest_habitat",
            "dir": d_forest,
            "filename": "Hansen_GFC-2023-v1.11_lossyear_20N_070E.tif",
            "url": "https://storage.googleapis.com/earthenginepartners-hansen/GFC-2023-v1.11/Hansen_GFC-2023-v1.11_lossyear_20N_070E.tif",
            "expected_bytes": 18729153,
            "crs": "EPSG:4326",
            "spatial_res": "1 arc-sec (~30 m)",
            "bbox": "70.0,10.0,80.0,20.0",
            "temporal": "2001–2023 (annual loss year 1–23)",
            "licence": "CC-BY 4.0",
            "legal_basis": "N/A (CC-BY 4.0)",
            "attribution": "Hansen/UMD/Google/USGS/NASA (2023 v1.11), CC-BY 4.0",
            "variables": "lossyear (0=no loss, 1–23=2001–2023)",
        },
        {
            "dataset_id": "DS_HANSEN_GFC_GAIN_20N070E",
            "dataset_name": "Hansen GFC 2023 v1.11 — Forest Cover Gain 2000–2012 (20N_070E)",
            "category_group": "forest_habitat",
            "dir": d_forest,
            "filename": "Hansen_GFC-2023-v1.11_gain_20N_070E.tif",
            "url": "https://storage.googleapis.com/earthenginepartners-hansen/GFC-2023-v1.11/Hansen_GFC-2023-v1.11_gain_20N_070E.tif",
            "expected_bytes": 13662875,
            "crs": "EPSG:4326",
            "spatial_res": "1 arc-sec (~30 m)",
            "bbox": "70.0,10.0,80.0,20.0",
            "temporal": "2000–2012",
            "licence": "CC-BY 4.0",
            "legal_basis": "N/A (CC-BY 4.0)",
            "attribution": "Hansen/UMD/Google/USGS/NASA (2023 v1.11), CC-BY 4.0",
            "variables": "forest_gain (0/1)",
        },
        # ---- 3. ENVIRONMENTAL: ISRIC SoilGrids v2.0 WCS Nilgiris AOI GeoTIFFs (250m) ----
        *[
            {
                "dataset_id": f"DS_SOILGRIDS_{prop.upper()}_NILGIRIS",
                "dataset_name": f"ISRIC SoilGrids v2.0 — {label} (0–5 cm mean, Nilgiris AOI)",
                "category_group": "environmental",
                "dir": d_env,
                "filename": f"soilgrids_nilgiris_{prop}_0-5cm_mean.tif",
                "url": (
                    f"https://maps.isric.org/mapserv?map=/map/{prop}.map"
                    f"&SERVICE=WCS&VERSION=2.0.1&REQUEST=GetCoverage"
                    f"&COVERAGEID={prop}_0-5cm_mean&FORMAT=image/tiff"
                    f"&SUBSET=long(76.2,77.0)&SUBSET=lat(11.0,11.6)"
                    f"&SUBSETTINGCRS=http://www.opengis.net/def/crs/EPSG/0/4326"
                ),
                "expected_bytes": 400000,
                "crs": "EPSG:4326",
                "spatial_res": "~250 m (0.0022 deg approx)",
                "bbox": "76.2,11.0,77.0,11.6",
                "temporal": "Static modelled baseline (~2020 profiles)",
                "licence": "CC-BY 4.0",
                "legal_basis": "N/A (CC-BY 4.0)",
                "attribution": "ISRIC — World Soil Information, SoilGrids v2.0 (Poggio et al., 2021), CC-BY 4.0",
                "variables": label,
            }
            for prop, label in (
                ("phh2o", "soil_pH_H2O_x10"),
                ("soc", "soil_organic_carbon_dg_kg"),
                ("clay", "soil_clay_g_kg"),
                ("sand", "soil_sand_g_kg"),
            )
        ],
    ]

    for spec in raster_specs:
        if total_bytes + spec["expected_bytes"] > max_batch_bytes:
            fail_rows.append({
                "dataset_id": spec["dataset_id"],
                "file_name": spec["filename"],
                "url": spec["url"],
                "error_type": "batch_budget_cap_50mb",
                "error_detail": f"Would exceed {max_batch_bytes} bytes cap",
                "retryable": "with_approval",
            })
            dl_rows.append({
                "dataset_id": spec["dataset_id"], "category_group": spec["category_group"],
                "files_valid": 0, "files_failed": 1, "bytes": 0, "mb": 0.0, "status": "skipped_budget_cap",
            })
            continue
        dest = spec["dir"] / spec["filename"]
        ok, status, bsize, sha = _stream_download(sess, spec["url"], dest)
        if not ok and spec.get("fallback_url"):
            ok, status, bsize, sha = _stream_download(sess, spec["fallback_url"], dest)
            used_url = spec["fallback_url"]
        else:
            used_url = spec["url"]

        if ok:
            tinfo = inspect_tiff_header(dest)
            dims = f"{tinfo.get('width')}x{tinfo.get('height')} ({tinfo.get('format')})"
            total_bytes += bsize
            _register(
                dataset_id=spec["dataset_id"],
                dataset_name=spec["dataset_name"],
                category_group=spec["category_group"],
                dest=dest,
                source_url=used_url,
                licence=spec["licence"],
                licence_basis=spec["legal_basis"],
                attribution=spec["attribution"],
                crs=spec["crs"],
                spatial_res=spec["spatial_res"],
                bbox=spec["bbox"],
                temporal=spec["temporal"],
                status=status,
                detail=f"tiff_valid; {dims}; bps={tinfo.get('bits_per_sample')}",
                bsize=bsize,
                sha=sha,
                dims=dims,
            )
            geo_rows.append({
                "dataset_id": spec["dataset_id"], "category_group": spec["category_group"],
                "file_format": "tif", "crs": spec["crs"], "spatial_resolution": spec["spatial_res"],
                "bbox_wgs84": spec["bbox"], "dimensions": dims, "temporal_coverage": spec["temporal"],
                "variables": spec["variables"],
            })
            if spec["category_group"] == "environmental":
                env_rows.append({
                    "dataset_id": spec["dataset_id"], "source": "ISRIC SoilGrids v2.0",
                    "variables": spec["variables"], "station_or_aoi": "Nilgiris AOI (76.2–77.0E, 11.0–11.6N)",
                    "temporal_coverage": spec["temporal"], "spatial_resolution": spec["spatial_res"],
                    "record_count_or_dims": dims, "licence": spec["licence"],
                })
            dl_rows.append({
                "dataset_id": spec["dataset_id"], "category_group": spec["category_group"],
                "files_valid": 1, "files_failed": 0, "bytes": bsize, "mb": round(bsize / (1024 * 1024), 4),
                "status": "acquired_complete",
            })
        else:
            fail_rows.append({
                "dataset_id": spec["dataset_id"], "file_name": spec["filename"],
                "url": used_url, "error_type": status.split(":", 1)[0],
                "error_detail": status, "retryable": "yes",
            })
            dl_rows.append({
                "dataset_id": spec["dataset_id"], "category_group": spec["category_group"],
                "files_valid": 0, "files_failed": 1, "bytes": 0, "mb": 0.0, "status": "failed",
            })
        time.sleep(0.2)

    # ---- 4. ENVIRONMENTAL: NASA POWER 16-station Western Ghats & Nilgiris Monthly Time-Series (2020–2024) ----
    power_params = "T2M,RH2M,PRECTOTCORR,WS2M,ALLSKY_SFC_SW_DWN,GWETTOP,GWETROOT"
    power_csv_rows: list[dict[str, Any]] = []
    power_raw_bundle: dict[str, Any] = {
        "source": "NASA Langley Research Center POWER Project (MERRA-2 / SYN1DEG)",
        "licence": "U.S. Government Public Domain (NASA ESDIS Open Data Policy)",
        "legal_basis": "17 U.S.C. § 105 (U.S. Government Work, public domain)",
        "temporal_coverage": "2020-01 to 2024-12 (monthly + annual)",
        "spatial_resolution": "0.5° × 0.625° (MERRA-2) / 1° (SYN1DEG)",
        "crs": "EPSG:4326",
        "parameters": power_params.split(","),
        "stations": [],
    }
    power_ok_cnt = 0
    power_fail_cnt = 0
    for st in WG_CLIMATE_STATIONS:
        url = (
            f"https://power.larc.nasa.gov/api/temporal/monthly/point"
            f"?parameters={power_params}&community=AG"
            f"&longitude={st['lon']}&latitude={st['lat']}"
            f"&start=2020&end=2024&format=JSON"
        )
        try:
            r = sess.get(url, timeout=(15, 30))
            r.raise_for_status()
            obj = r.json()
            params_dict = (obj.get("properties") or {}).get("parameter") or {}
            power_raw_bundle["stations"].append({
                **st,
                "elevation_m": (obj.get("geometry") or {}).get("coordinates", [None, None, None])[2],
                "parameter_units": obj.get("parameters", {}),
                "data": params_dict,
            })
            # Flatten tidy rows (station x YYYYMM)
            all_months = sorted({m for pd in params_dict.values() for m in pd.keys()})
            for ym in all_months:
                row = {
                    "station_id": st["station_id"],
                    "site_name": st["site_name"],
                    "subregion": st["subregion"],
                    "latitude": st["lat"],
                    "longitude": st["lon"],
                    "elevation_m": (obj.get("geometry") or {}).get("coordinates", [None, None, None])[2],
                    "year_month": ym,
                }
                for pname in power_params.split(","):
                    row[pname] = params_dict.get(pname, {}).get(ym, "")
                power_csv_rows.append(row)
            power_ok_cnt += 1
        except Exception as exc:
            power_fail_cnt += 1
            fail_rows.append({
                "dataset_id": "DS_NASA_POWER_WG_CLIMATE",
                "file_name": f"{st['station_id']}.json",
                "url": url,
                "error_type": type(exc).__name__,
                "error_detail": str(exc),
                "retryable": "yes",
            })
        time.sleep(0.15)

    power_bytes = 0
    power_files_ok = 0
    if power_csv_rows:
        p_csv = d_env / "nasa_power_wg_16stations_monthly_2020_2024.csv"
        p_json = d_env / "nasa_power_wg_16stations_monthly_2020_2024.json"
        _write_csv(
            p_csv,
            ["station_id", "site_name", "subregion", "latitude", "longitude", "elevation_m", "year_month", *power_params.split(",")],
            power_csv_rows,
        )
        p_json.write_text(json.dumps(power_raw_bundle, indent=2), encoding="utf-8")
        for fp, dims_lbl in ((p_csv, f"{len(power_csv_rows)} rows (16 stations)"), (p_json, f"{power_ok_cnt} stations")):
            bs = fp.stat().st_size
            sha = compute_sha256(fp)
            total_bytes += bs
            power_bytes += bs
            power_files_ok += 1
            _register(
                dataset_id="DS_NASA_POWER_WG_CLIMATE",
                dataset_name="NASA POWER Monthly Climate & Soil Moisture (16 WG/Nilgiris stations, 2020–2024)",
                category_group="environmental",
                dest=fp,
                source_url="https://power.larc.nasa.gov/api/temporal/monthly/point",
                licence="U.S. Government Public Domain (NASA ESDIS)",
                licence_basis="17 U.S.C. § 105 (U.S. Government Work, public domain)",
                attribution="NASA Langley Research Center POWER Project (MERRA-2 / SYN1DEG); citation encouraged",
                crs="EPSG:4326",
                spatial_res="0.5° × 0.625° (MERRA-2) / 1° (SYN1DEG)",
                bbox="73.658,9.467,77.233,17.923",
                temporal="2020-01 to 2024-12",
                status="downloaded_valid",
                detail=f"power_stations_ok={power_ok_cnt}/{len(WG_CLIMATE_STATIONS)}",
                bsize=bs,
                sha=sha,
                dims=dims_lbl,
            )
        env_rows.append({
            "dataset_id": "DS_NASA_POWER_WG_CLIMATE",
            "source": "NASA POWER (MERRA-2 / SYN1DEG)",
            "variables": power_params,
            "station_or_aoi": "16 Western Ghats & Nilgiris stations",
            "temporal_coverage": "2020-01 to 2024-12 (monthly + annual)",
            "spatial_resolution": "0.5° × 0.625° / 1°",
            "record_count_or_dims": f"{len(power_csv_rows)} station-month rows",
            "licence": "U.S. Government Public Domain",
        })
    dl_rows.append({
        "dataset_id": "DS_NASA_POWER_WG_CLIMATE", "category_group": "environmental",
        "files_valid": power_files_ok, "files_failed": power_fail_cnt,
        "bytes": power_bytes, "mb": round(power_bytes / (1024 * 1024), 4),
        "status": "acquired_complete" if power_fail_cnt == 0 and power_files_ok == 2 else ("acquired_partial" if power_files_ok > 0 else "failed"),
    })

    # Write explanatory README in aquatic/ (transparently explaining held oversized / custom-licence items)
    (d_aquatic / "README.md").write_text(
        "\n".join([
            "# Phase 5B Aquatic Environmental Data Area",
            "",
            "**Status:** `0` aquatic raster/vector files downloaded in this `< 50 MB` batch.",
            "",
            "## Verified aquatic sources held pending approval / licence review",
            "- **`JRC Global Surface Water` (`occurrence_70E_20Nv1_4_2021.tif`):** **`46.87 MB`** (EU Open Data / CC-BY 4.0 equiv.) — exceeds remaining `< 50 MB` batch budget after Terrain + Forest + Soil + Climate (`~43 MB`). Ready for Phase 5C on approval.",
            "- **`HydroBASINS` (`hybas_as_lev06_v1c.zip`):** **`12.28 MB`** — uses custom `HydroSHEDS Licence Agreement` (free incl. commercial, NOT literally CC0/CC-BY/CC-BY-SA). Held for explicit approval.",
            "- **`HydroRIVERS` (`HydroRIVERS_v10_as_shp.zip`):** **`86.32 MB`** — exceeds 50 MB cap + custom `HydroSHEDS Licence Agreement`.",
            "- **`GEMStat` (`https://gemstat.org/data/`):** Portal reachable (`HTTP 200`); Zenodo query returned `HTTP 500`. Manual country-filtered export required (verify station density & per-station licence for Western Ghats).",
        ]) + "\n",
        encoding="utf-8",
    )

    # Save request provenance JSON inside datasets/phase5b/metadata/
    (d_meta / "phase5b_aoi_and_stations.json").write_text(
        json.dumps({
            "nilgiris_soilgrids_bbox_wgs84": [76.2, 11.0, 77.0, 11.6],
            "copernicus_dem_tiles": ["N11E076 (Ooty/Nilgiris)", "N10E076 (Anamalai/Valparai/Silent Valley)"],
            "hansen_gfc_tile": "20N_070E (10–20°N, 70–80°E — entire WG)",
            "nasa_power_stations": WG_CLIMATE_STATIONS,
        }, indent=2),
        encoding="utf-8",
    )

    # Licence audit CSV (acquired + explicitly held/excluded sources)
    lic_audit_rows = [
        {
            "dataset_id": r["dataset_id"],
            "licence": r["licence"],
            "legal_basis": r["legal_basis"],
            "commercial_reuse": "yes_with_attribution" if "CC-BY" in r["licence"] or "Copernicus" in r["licence"] else "public_domain",
            "phase5b_decision": "approved_and_acquired",
            "notes": r["attribution"],
        }
        for r in manifest_rows
    ] + [
        {"dataset_id": "DS_ESA_WORLDCOVER_N09E075", "licence": "CC-BY 4.0", "legal_basis": "N/A", "commercial_reuse": "yes_with_attribution", "phase5b_decision": "held_exceeds_50mb_budget (72.09 MB)", "notes": "Approve dedicated Phase 5C download for 10m Southern WG land cover"},
        {"dataset_id": "DS_HANSEN_GFC_TREECOVER2000", "licence": "CC-BY 4.0", "legal_basis": "N/A", "commercial_reuse": "yes_with_attribution", "phase5b_decision": "held_exceeds_50mb_budget (139.92 MB)", "notes": "2000 baseline canopy cover percent"},
        {"dataset_id": "DS_COP_DEM_GLO30_N11E076", "licence": "Copernicus Open Access (CC-BY 4.0 equiv.)", "legal_basis": "EU Copernicus Regulation", "commercial_reuse": "yes_with_attribution", "phase5b_decision": "held_exceeds_50mb_budget (42.13 MB)", "notes": "GLO-90 (5.11 MB) acquired instead for initial batch"},
        {"dataset_id": "DS_JRC_GSW_OCCURRENCE_70E20N", "licence": "EU Open Data / CC-BY 4.0 equiv.", "legal_basis": "European Commission Reuse Decision", "commercial_reuse": "yes_with_attribution", "phase5b_decision": "held_exceeds_50mb_budget (46.87 MB)", "notes": "Surface water occurrence 1984–2021; approve for Phase 5C"},
        {"dataset_id": "DS_HYDROSHEDS_HYDROBASINS_AS", "licence": "HydroSHEDS Licence Agreement (custom)", "legal_basis": "Custom free-incl-commercial terms", "commercial_reuse": "yes_with_attribution", "phase5b_decision": "held_non_cc_custom_licence (12.28 MB)", "notes": "Not literally CC0/CC-BY/CC-BY-SA; awaiting explicit sign-off"},
        {"dataset_id": "DS_HYDROSHEDS_HYDRORIVERS_AS", "licence": "HydroSHEDS Licence Agreement (custom)", "legal_basis": "Custom free-incl-commercial terms", "commercial_reuse": "yes_with_attribution", "phase5b_decision": "held_non_cc_and_exceeds_50mb (86.32 MB)", "notes": "Awaiting explicit sign-off"},
        {"dataset_id": "DS_CHIRPS_V3_2024_07", "licence": "Public Domain (USGS/CHC)", "legal_basis": "U.S. Gov collaborative open data", "commercial_reuse": "public_domain", "phase5b_decision": "held_exceeds_50mb_budget (22.25 MB global month)", "notes": "NASA POWER 60-month WG rainfall acquired instead"},
        {"dataset_id": "DS_OPENTOPOGRAPHY_SRTM", "licence": "U.S. Gov Public Domain", "legal_basis": "17 U.S.C. § 105", "commercial_reuse": "public_domain", "phase5b_decision": "blocked_http_401_api_key_required", "notes": "Use Copernicus DEM GLO-90 instead (no auth)"},
        {"dataset_id": "DS_COPERNICUS_ERA5_CDS", "licence": "Copernicus / CC-BY 4.0", "legal_basis": "EU Copernicus C3S", "commercial_reuse": "yes_with_attribution", "phase5b_decision": "requires_cds_account_key", "notes": "NASA POWER provides immediate keyless MERRA-2 baseline"},
        {"dataset_id": "DS_WORLDCLIM_V2", "licence": "Non-commercial / written permission required", "legal_basis": "N/A", "commercial_reuse": "no_non_commercial", "phase5b_decision": "excluded_licence_policy", "notes": "Commercial restriction"},
        {"dataset_id": "DS_WDPA_PROTECTED_PLANET", "licence": "Protected Planet non-commercial terms", "legal_basis": "N/A", "commercial_reuse": "no_non_commercial", "phase5b_decision": "excluded_licence_policy", "notes": "Commercial use requires IBAT"},
        {"dataset_id": "DS_LILA_CAMERA_TRAPS", "licence": "CDLA-Permissive-1.0", "legal_basis": "N/A", "commercial_reuse": "yes_with_attribution", "phase5b_decision": "held_cdla_on_hold", "notes": "Kept on hold per Phase 5A/5B instructions"},
    ]

    # Write all 9 required deliverables
    _write_csv(
        pm.metadata_dir / "phase5b_dataset_manifest.csv",
        [
            "dataset_id", "dataset_name", "category_group", "relative_path", "file_format",
            "bytes", "mb", "sha256", "dimensions_or_records", "crs", "spatial_resolution",
            "bbox_wgs84", "temporal_coverage", "licence", "legal_basis", "attribution",
            "source_url", "validation_status", "validation_detail", "duplicate_status",
            "acquisition_status",
        ],
        manifest_rows,
    )
    _write_csv(
        pm.metadata_dir / "phase5b_geospatial_coverage.csv",
        ["dataset_id", "category_group", "file_format", "crs", "spatial_resolution", "bbox_wgs84", "dimensions", "temporal_coverage", "variables"],
        geo_rows,
    )
    _write_csv(
        pm.metadata_dir / "phase5b_environmental_coverage.csv",
        ["dataset_id", "source", "variables", "station_or_aoi", "temporal_coverage", "spatial_resolution", "record_count_or_dims", "licence"],
        env_rows,
    )
    _write_csv(
        pm.metadata_dir / "phase5b_licence_audit.csv",
        ["dataset_id", "licence", "legal_basis", "commercial_reuse", "phase5b_decision", "notes"],
        lic_audit_rows,
    )
    _write_csv(
        pm.reports_dir / "phase5b_download_report.csv",
        ["dataset_id", "category_group", "files_valid", "files_failed", "bytes", "mb", "status"],
        dl_rows,
    )
    _write_csv(
        pm.metadata_dir / "phase5b_duplicate_audit.csv",
        ["dataset_id", "relative_path", "sha256", "duplicate_status", "matches_ref"],
        dup_rows,
    )
    _write_csv(
        pm.reports_dir / "phase5b_acquisition_failures.csv",
        ["dataset_id", "file_name", "url", "error_type", "error_detail", "retryable"],
        fail_rows,
    )

    cat_counts = Counter(r["category_group"] for r in manifest_rows)
    payload = {
        "schema_version": "5b.geoenv.1",
        "phase": "5B_western_ghats_geospatial_environmental_acquisition",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "batch_budget_cap_mb": round(max_batch_bytes / (1024 * 1024), 2),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 3),
        "within_50mb_budget": total_bytes <= max_batch_bytes,
        "total_files_valid": len(manifest_rows),
        "total_failures_logged": len(fail_rows),
        "category_file_counts": dict(cat_counts),
        "nasa_power_stations_ok": power_ok_cnt,
        "nasa_power_rows": len(power_csv_rows),
        "duplicates_found": sum(1 for r in dup_rows if r["duplicate_status"] != "unique"),
        "aquatic_rasters_downloaded": 0,
        "videos_downloaded": 0,
        "cdla_downloaded": 0,
        "outputs": [
            "datasets/metadata/phase5b_dataset_manifest.csv",
            "datasets/metadata/phase5b_geospatial_coverage.csv",
            "datasets/metadata/phase5b_environmental_coverage.csv",
            "datasets/metadata/phase5b_licence_audit.csv",
            "datasets/reports/phase5b_download_report.csv",
            "datasets/metadata/phase5b_duplicate_audit.csv",
            "datasets/reports/phase5b_acquisition_failures.csv",
            "datasets/reports/phase5b_acquisition_report.json",
            "datasets/reports/phase5b_acquisition_report.md",
        ],
    }
    (pm.reports_dir / "phase5b_acquisition_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# Phase 5B — Western Ghats Geospatial & Environmental Acquisition Report",
        "",
        f"- **Total batch size:** **`{payload['total_mb']:.3f} MB`** (`<= 50.00 MB` budget: `{payload['within_50mb_budget']}`)",
        f"- **Valid files acquired:** `{len(manifest_rows)}` | **Failures logged:** `{len(fail_rows)}` | **Exact duplicates:** `{payload['duplicates_found']}`",
        f"- **Category file counts:** `{dict(cat_counts)}`",
        f"- **NASA POWER stations:** `{power_ok_cnt}/{len(WG_CLIMATE_STATIONS)}` (`{len(power_csv_rows)}` station-month rows, `2020-01` to `2024-12`)",
        f"- **Videos / CDLA / preprocessing:** `0 / 0 / none`",
        "",
        "## Acquired Files",
        "| Dataset ID | Category | Format | MB | CRS | Resolution | Licence |",
        "|---|---|---|---:|---|---|---|",
        *[
            f"| `{r['dataset_id']}` | `{r['category_group']}` | `{r['file_format']}` | {r['mb']:.4f} | {r['crs']} | {r['spatial_resolution']} | {r['licence']} |"
            for r in manifest_rows
        ],
        "",
        "## Oversized / Auth-Gated / Custom-Licence Sources Held (Not Downloaded)",
        "- **`ESA WorldCover 10m` (`N09E075`, Southern WG):** `72.09 MB` (`CC-BY 4.0`) — exceeds 50 MB cap.",
        "- **`Hansen GFC treecover2000` (`20N_070E`):** `139.92 MB` (`CC-BY 4.0`) — exceeds 50 MB cap.",
        "- **`Copernicus DEM GLO-30` (`N11E076` / `N10E076`):** `42.13 MB` / `43.80 MB` — GLO-90 (~5 MB each) acquired instead.",
        "- **`JRC Global Surface Water` (`occurrence_70E_20Nv1_4_2021.tif`):** `46.87 MB` (EU Open Data) — held for Phase 5C.",
        "- **`CHIRPS v3.0` (`2024.07` global monthly):** `22.25 MB` (Public Domain) — held; NASA POWER covers 60 WG months.",
        "- **`HydroSHEDS` `HydroBASINS` (`12.28 MB`) / `HydroRIVERS` (`86.32 MB`):** Custom `HydroSHEDS Licence Agreement` — held for explicit sign-off.",
        "- **`OpenTopography SRTM`:** `HTTP 401` (API key required). **`ERA5 CDS`:** requires CDS account/API key.",
        "- **`WorldClim v2.1` & `WDPA`:** non-commercial restrictions (excluded). **`CDLA-Permissive-1.0`:** kept on hold.",
    ]
    (pm.reports_dir / "phase5b_acquisition_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    out = run_phase5b_acquisition()
    print(json.dumps({
        "total_mb": out["total_mb"],
        "within_50mb_budget": out["within_50mb_budget"],
        "total_files_valid": out["total_files_valid"],
        "total_failures_logged": out["total_failures_logged"],
        "category_file_counts": out["category_file_counts"],
        "nasa_power_stations_ok": out["nasa_power_stations_ok"],
        "nasa_power_rows": out["nasa_power_rows"],
    }, indent=2))
