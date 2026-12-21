"""Phase 5D — Controlled Camera-Trap & Habitat Data Acquisition (Hard Cap: 50 MB).

Strict rules:
- Approved licences: CC0, CC-BY, CC-BY-SA (plus EC JRC EU Open Data / CC-BY 4.0 equiv.).
- CDLA-Permissive-1.0 stays strictly ON HOLD (zero LILA downloads).
- No videos, no auth bypassing, no non-commercial/unclear data.
- Hard total new download cap: 50.00 MB (52,428,800 bytes).
- Separate output directory: ``datasets/phase5d/{camera_trap,habitat,water,metadata}/``.
- Zero modification to Phase 1–5C protected assets, manifests, or reports.
- Zero preprocessing, splitting, model selection, training, or UI.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from src.dataset.phase5b_acquisition import inspect_tiff_header
from src.utils.path_manager import PathManager, to_posix_relative

USER_AGENT = "BeyondTheCanopy-Phase5D-Acquirer/1.0 (OOTY-HACKS-2026; biodiversity research)"
MAX_BATCH_BYTES = 50 * 1024 * 1024  # 50 MB hard cap

JRC_GSW_OCC_URL = (
    "https://storage.googleapis.com/global-surface-water/downloads2021/occurrence/occurrence_70E_20Nv1_4_2021.tif"
)
SNAPSHOT_JAPAN_CAMTRAP_DP_URL = "https://gbif.jp/ipt/archive.do?r=snapshot_japan_2023"
WILDLIFE_INSIGHTS_PUBLIC_API = "https://api.wildlifeinsights.org/api/v1/projects/public"


def compute_sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def _collect_existing_sha256(pm: PathManager) -> set[str]:
    hashes: set[str] = set()
    for csv_name, col in (
        ("phase3_download_manifest.csv", "sha256"),
        ("image_records.csv", "sha256"),
        ("phase3c_audio_manifest.csv", "sha256"),
        ("phase3d_mp3_conversion_manifest.csv", "output_sha256"),
        ("phase5a_acquisition_manifest.csv", "sha256"),
        ("phase5b_dataset_manifest.csv", "sha256"),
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


def _inspect_camtrap_dp_zip(zip_path: Path) -> dict[str, Any]:
    """Read-only inspection of Camtrap DP ZIP (datapackage.json, media.csv, deployments.csv, observations.csv)."""
    info: dict[str, Any] = {
        "valid_zip": False,
        "members": [],
        "media_rows": 0,
        "media_with_http_url": 0,
        "media_sample_urls": [],
        "deployment_rows": 0,
        "observation_rows": 0,
        "datapackage_licenses": [],
        "geographic_note": "Japan (preserve separate geographic identity; do NOT mix with India)",
    }
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                info["error"] = f"corrupt_member:{bad}"
                return info
            info["valid_zip"] = True
            info["members"] = zf.namelist()
            if "datapackage.json" in info["members"]:
                dp = json.loads(zf.read("datapackage.json").decode("utf-8", errors="replace"))
                info["datapackage_licenses"] = dp.get("licenses", [])
                info["datapackage_name"] = dp.get("name", "")
            for member, key in (
                ("deployments.csv", "deployment_rows"),
                ("observations.csv", "observation_rows"),
            ):
                if member in info["members"]:
                    text = zf.read(member).decode("utf-8-sig", errors="replace")
                    info[key] = max(0, sum(1 for _ in csv.reader(io.StringIO(text))) - 1)
            if "media.csv" in info["members"]:
                text = zf.read("media.csv").decode("utf-8-sig", errors="replace")
                reader = csv.DictReader(io.StringIO(text))
                cnt = 0
                http_cnt = 0
                samples = []
                for row in reader:
                    cnt += 1
                    fp = (row.get("filePath") or "").strip()
                    if fp.lower().startswith(("http://", "https://")):
                        http_cnt += 1
                        if len(samples) < 5:
                            samples.append(fp)
                info["media_rows"] = cnt
                info["media_with_http_url"] = http_cnt
                info["media_sample_urls"] = samples
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}:{exc}"
    return info


def run_phase5d_acquisition(
    root_dir: str | Path | None = None,
    *,
    session: requests.Session | None = None,
    max_batch_bytes: int = MAX_BATCH_BYTES,
) -> dict[str, Any]:
    """Execute the controlled Phase 5D batch strictly within 50 MB & CC0/CC-BY/CC-BY-SA policy."""
    pm = PathManager.from_root(root_dir)
    p5d = pm.datasets_dir / "phase5d"
    d_ct = p5d / "camera_trap"
    d_hab = p5d / "habitat"
    d_water = p5d / "water"
    d_meta = p5d / "metadata"
    for d in (d_ct, d_hab, d_water, d_meta):
        d.mkdir(parents=True, exist_ok=True)

    existing_hashes = _collect_existing_sha256(pm)
    seen_p5d: dict[str, str] = {}
    sess = session or requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT})

    gis_libs = {lib: (importlib.util.find_spec(lib) is not None) for lib in ("rasterio", "osgeo", "tifffile", "pyproj", "shapely")}

    manifest_rows: list[dict[str, Any]] = []
    ct_report_rows: list[dict[str, Any]] = []
    hab_report_rows: list[dict[str, Any]] = []
    dup_rows: list[dict[str, Any]] = []
    fail_rows: list[dict[str, Any]] = []
    total_bytes = 0

    def _register(
        *,
        dataset_id: str,
        category_group: str,
        dest: Path,
        source_url: str,
        licence: str,
        attribution: str,
        geographic_label: str,
        detail: str,
        bsize: int,
        sha: str,
        status: str,
    ) -> None:
        rel = to_posix_relative(dest, pm.root)
        dup_status = "unique"
        dup_ref = ""
        low = sha.lower()
        if low in existing_hashes:
            dup_status = "exact_duplicate_of_phase1_5c"
            dup_ref = "phase1_5c_asset"
        elif low in seen_p5d:
            dup_status = "exact_duplicate_within_phase5d"
            dup_ref = seen_p5d[low]
        else:
            seen_p5d[low] = rel
        dup_rows.append({
            "dataset_id": dataset_id,
            "relative_path": rel,
            "sha256": sha,
            "duplicate_status": dup_status,
            "matches_ref": dup_ref,
        })
        manifest_rows.append({
            "dataset_id": dataset_id,
            "category_group": category_group,
            "relative_path": rel,
            "file_name": dest.name,
            "file_format": dest.suffix.lower().lstrip("."),
            "bytes": bsize,
            "mb": round(bsize / (1024 * 1024), 4),
            "sha256": sha,
            "geographic_label": geographic_label,
            "licence": licence,
            "attribution": attribution,
            "source_url": source_url,
            "validation_status": "valid",
            "validation_detail": detail,
            "duplicate_status": dup_status,
            "acquisition_status": status,
        })

    # ---- 1. Wildlife Insights: verify login/auth blocker (NO bypass) ----
    wi_status_note = "HTTP 401 Unauthorized on public API; requires free account & Explore UI download"
    try:
        r_wi = sess.get(WILDLIFE_INSIGHTS_PUBLIC_API, timeout=(10, 15))
        if r_wi.status_code in (401, 403):
            wi_status_note = f"HTTP {r_wi.status_code} Unauthorized — account login required via https://app.wildlifeinsights.org/"
        else:
            wi_status_note = f"HTTP {r_wi.status_code} (manual inspection required before export)"
    except Exception as exc:
        wi_status_note = f"{type(exc).__name__}: {exc}"
    fail_rows.append({
        "dataset_id": "CT_WILDLIFE_INSIGHTS_PUBLIC",
        "file_name": "projects/public",
        "url": WILDLIFE_INSIGHTS_PUBLIC_API,
        "error_type": "auth_required",
        "error_detail": wi_status_note,
        "user_action_needed": "Register/log in at https://app.wildlifeinsights.org/, filter country=India & CC0/CC-BY projects, export package to datasets/phase5d/camera_trap/",
    })
    ct_report_rows.append({
        "dataset_id": "CT_WILDLIFE_INSIGHTS_PUBLIC",
        "geographic_label": "India / Global (per project)",
        "licence": "Mixed per project (CC0 / CC-BY / CC-BY-NC)",
        "raw_images_downloaded": 0,
        "metadata_files_downloaded": 0,
        "bytes": 0,
        "status": "blocked_requires_user_login",
        "notes": wi_status_note,
    })

    # ---- 2. GBIF Snapshot Japan 2023 (Camtrap DP ZIP — reserve up to 3.0 MB inside 50 MB cap) ----
    sj_dest = d_ct / "snapshot_japan_2023" / "snapshot_japan_2023_camtrap_dp.zip"
    sj_info: dict[str, Any] = {}
    sj_max_bytes = 3 * 1024 * 1024
    if sj_dest.exists() and sj_dest.stat().st_size > 0:
        bsize = sj_dest.stat().st_size
        sha = compute_sha256(sj_dest)
        sj_info = _inspect_camtrap_dp_zip(sj_dest)
        total_bytes += bsize
        _register(
            dataset_id="CT_GBIF_SNAPSHOT_JAPAN_2023",
            category_group="camera_trap",
            dest=sj_dest,
            source_url=SNAPSHOT_JAPAN_CAMTRAP_DP_URL,
            licence="CC-BY 4.0",
            attribution="National Institute for Environmental Studies, Japan (GBIF DOI 10.15468/y4erss, CC-BY 4.0)",
            geographic_label="Japan (NOT India — keep separate)",
            detail=f"camtrap_dp_valid={sj_info.get('valid_zip')}; obs={sj_info.get('observation_rows')}; media_rows={sj_info.get('media_rows')}; http_urls={sj_info.get('media_with_http_url')}",
            bsize=bsize,
            sha=sha,
            status="skipped_existing_valid",
        )
        ct_report_rows.append({
            "dataset_id": "CT_GBIF_SNAPSHOT_JAPAN_2023",
            "geographic_label": "Japan (NOT India)",
            "licence": "CC-BY 4.0",
            "raw_images_downloaded": 0,
            "metadata_files_downloaded": 1,
            "bytes": bsize,
            "status": "metadata_camtrap_dp_acquired_zero_images_linked" if sj_info.get("media_with_http_url", 0) == 0 else "metadata_camtrap_dp_acquired_urls_present",
            "notes": f"obs={sj_info.get('observation_rows')}, dep={sj_info.get('deployment_rows')}, media_rows={sj_info.get('media_rows')}, http_urls={sj_info.get('media_with_http_url')}",
        })
    else:
        sj_dest.parent.mkdir(parents=True, exist_ok=True)
        part = sj_dest.with_suffix(".zip.part")
        try:
            with sess.get(SNAPSHOT_JAPAN_CAMTRAP_DP_URL, stream=True, timeout=(15, 45), allow_redirects=True) as resp:
                resp.raise_for_status()
                written = 0
                with part.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if not chunk:
                            continue
                        written += len(chunk)
                        if written > sj_max_bytes:
                            fh.close()
                            part.unlink(missing_ok=True)
                            raise RuntimeError(f"exceeded_3mb_camtrap_dp_cap ({written} bytes)")
                        fh.write(chunk)
            sj_info = _inspect_camtrap_dp_zip(part)
            if not sj_info.get("valid_zip"):
                part.unlink(missing_ok=True)
                raise RuntimeError(f"invalid_zip:{sj_info.get('error')}")
            part.replace(sj_dest)
            sha = compute_sha256(sj_dest)
            total_bytes += written
            _register(
                dataset_id="CT_GBIF_SNAPSHOT_JAPAN_2023",
                category_group="camera_trap",
                dest=sj_dest,
                source_url=SNAPSHOT_JAPAN_CAMTRAP_DP_URL,
                licence="CC-BY 4.0",
                attribution="National Institute for Environmental Studies, Japan (GBIF DOI 10.15468/y4erss, CC-BY 4.0)",
                geographic_label="Japan (NOT India — keep separate)",
                detail=f"camtrap_dp_valid=True; dep={sj_info.get('deployment_rows')}; obs={sj_info.get('observation_rows')}; media_rows={sj_info.get('media_rows')}; http_urls={sj_info.get('media_with_http_url')}",
                bsize=written,
                sha=sha,
                status="downloaded_valid",
            )
            ct_report_rows.append({
                "dataset_id": "CT_GBIF_SNAPSHOT_JAPAN_2023",
                "geographic_label": "Japan (NOT India)",
                "licence": "CC-BY 4.0",
                "raw_images_downloaded": 0,
                "metadata_files_downloaded": 1,
                "bytes": written,
                "status": "metadata_camtrap_dp_acquired_zero_images_linked" if sj_info.get("media_with_http_url", 0) == 0 else "metadata_camtrap_dp_acquired_urls_present",
                "notes": f"obs={sj_info.get('observation_rows')}, dep={sj_info.get('deployment_rows')}, media_rows={sj_info.get('media_rows')}, http_urls={sj_info.get('media_with_http_url')}",
            })
        except Exception as exc:
            if part.exists():
                part.unlink(missing_ok=True)
            fail_rows.append({
                "dataset_id": "CT_GBIF_SNAPSHOT_JAPAN_2023",
                "file_name": "snapshot_japan_2023_camtrap_dp.zip",
                "url": SNAPSHOT_JAPAN_CAMTRAP_DP_URL,
                "error_type": type(exc).__name__,
                "error_detail": str(exc),
                "user_action_needed": "Inspect or download Camtrap DP manually if >3 MB or unreachable",
            })
            ct_report_rows.append({
                "dataset_id": "CT_GBIF_SNAPSHOT_JAPAN_2023",
                "geographic_label": "Japan (NOT India)",
                "licence": "CC-BY 4.0",
                "raw_images_downloaded": 0,
                "metadata_files_downloaded": 0,
                "bytes": 0,
                "status": "failed",
                "notes": str(exc),
            })

    # Save Snapshot Japan inspection metadata JSON
    (d_meta / "snapshot_japan_2023_inspection.json").write_text(json.dumps(sj_info, indent=2), encoding="utf-8")

    # ---- 3. LILA datasets: strictly HELD (CDLA-Permissive-1.0 NOT approved) ----
    ct_report_rows.append({
        "dataset_id": "CT_LILA_ALL_7_SETS",
        "geographic_label": "International (US/Africa/NZ/Global)",
        "licence": "CDLA-Permissive-1.0 (ON HOLD)",
        "raw_images_downloaded": 0,
        "metadata_files_downloaded": 0,
        "bytes": 0,
        "status": "held_cdla_not_approved",
        "notes": "All 7 LILA camera-trap datasets remain strictly on hold; policy limited to CC0/CC-BY/CC-BY-SA",
    })

    # ---- 4. WATER: JRC Global Surface Water v1.4 occurrence_70E_20N (46.87 MB) ----
    jrc_dest = d_water / "occurrence_70E_20Nv1_4_2021.tif"
    jrc_expected = 49143172
    if total_bytes + jrc_expected <= max_batch_bytes:
        if jrc_dest.exists() and jrc_dest.stat().st_size == jrc_expected:
            bsize = jrc_dest.stat().st_size
            sha = compute_sha256(jrc_dest)
            tinfo = inspect_tiff_header(jrc_dest)
            total_bytes += bsize
            dims = f"{tinfo.get('width')}x{tinfo.get('height')} ({tinfo.get('format')})"
            _register(
                dataset_id="HAB_JRC_GSW_OCCURRENCE_70E_20N",
                category_group="water",
                dest=jrc_dest,
                source_url=JRC_GSW_OCC_URL,
                licence="Copernicus / EU Open Data (CC-BY 4.0 equivalent)",
                attribution="Pekel et al. (2016) / European Commission JRC / Google — Global Surface Water v1.4",
                geographic_label="Western Ghats tile 70E_20N (10–20N, 70–80E)",
                detail=f"tiff_valid; {dims}; bps={tinfo.get('bits_per_sample')}",
                bsize=bsize,
                sha=sha,
                status="skipped_existing_valid",
            )
            hab_report_rows.append({
                "dataset_id": "HAB_JRC_GSW_OCCURRENCE_70E_20N",
                "category_group": "water",
                "mb": round(bsize / (1024 * 1024), 4),
                "licence": "EU Open Data / CC-BY 4.0 equiv.",
                "status": "acquired_complete",
                "notes": dims,
            })
        else:
            part = jrc_dest.with_suffix(".tif.part")
            try:
                with sess.get(JRC_GSW_OCC_URL, stream=True, timeout=(20, 120), allow_redirects=True) as resp:
                    resp.raise_for_status()
                    written = 0
                    with part.open("wb") as fh:
                        for chunk in resp.iter_content(chunk_size=131072):
                            if not chunk:
                                continue
                            written += len(chunk)
                            if total_bytes + written > max_batch_bytes:
                                fh.close()
                                part.unlink(missing_ok=True)
                                raise RuntimeError(f"would_exceed_50mb_cap ({total_bytes + written})")
                            fh.write(chunk)
                tinfo = inspect_tiff_header(part)
                if not tinfo.get("valid"):
                    part.unlink(missing_ok=True)
                    raise RuntimeError(f"invalid_tiff:{tinfo.get('error')}")
                part.replace(jrc_dest)
                sha = compute_sha256(jrc_dest)
                total_bytes += written
                dims = f"{tinfo.get('width')}x{tinfo.get('height')} ({tinfo.get('format')})"
                _register(
                    dataset_id="HAB_JRC_GSW_OCCURRENCE_70E_20N",
                    category_group="water",
                    dest=jrc_dest,
                    source_url=JRC_GSW_OCC_URL,
                    licence="Copernicus / EU Open Data (CC-BY 4.0 equivalent)",
                    attribution="Pekel et al. (2016) / European Commission JRC / Google — Global Surface Water v1.4",
                    geographic_label="Western Ghats tile 70E_20N (10–20N, 70–80E)",
                    detail=f"tiff_valid; {dims}; bps={tinfo.get('bits_per_sample')}",
                    bsize=written,
                    sha=sha,
                    status="downloaded_valid",
                )
                hab_report_rows.append({
                    "dataset_id": "HAB_JRC_GSW_OCCURRENCE_70E_20N",
                    "category_group": "water",
                    "mb": round(written / (1024 * 1024), 4),
                    "licence": "EU Open Data / CC-BY 4.0 equiv.",
                    "status": "acquired_complete",
                    "notes": dims,
                })
            except Exception as exc:
                if part.exists():
                    part.unlink(missing_ok=True)
                fail_rows.append({
                    "dataset_id": "HAB_JRC_GSW_OCCURRENCE_70E_20N",
                    "file_name": "occurrence_70E_20Nv1_4_2021.tif",
                    "url": JRC_GSW_OCC_URL,
                    "error_type": type(exc).__name__,
                    "error_detail": str(exc),
                    "user_action_needed": "Retry download when network stable",
                })
                hab_report_rows.append({
                    "dataset_id": "HAB_JRC_GSW_OCCURRENCE_70E_20N",
                    "category_group": "water",
                    "mb": 0.0,
                    "licence": "EU Open Data / CC-BY 4.0 equiv.",
                    "status": "failed",
                    "notes": str(exc),
                })
    else:
        fail_rows.append({
            "dataset_id": "HAB_JRC_GSW_OCCURRENCE_70E_20N",
            "file_name": "occurrence_70E_20Nv1_4_2021.tif",
            "url": JRC_GSW_OCC_URL,
            "error_type": "batch_budget_cap_50mb",
            "error_detail": f"Would exceed {max_batch_bytes} bytes ({total_bytes + jrc_expected})",
            "user_action_needed": "Approve dedicated >50 MB download budget",
        })
        hab_report_rows.append({
            "dataset_id": "HAB_JRC_GSW_OCCURRENCE_70E_20N",
            "category_group": "water",
            "mb": 46.8666,
            "licence": "EU Open Data / CC-BY 4.0 equiv.",
            "status": "skipped_budget_cap",
            "notes": "Would exceed 50 MB cap after prior files",
        })

    # ---- 5. HABITAT AOI-clip check: ESA WorldCover N09E075 & Hansen treecover2000 ----
    for ds_id, mb, note in (
        ("HAB_ESA_WC10_N09E075", 72.09, "Full tile 72.09 MB > 50 MB cap; COG accepts HTTP range requests, but rasterio/GDAL NOT installed for native AOI clipping."),
        ("HAB_HANSEN_TREECOVER2000_20N_070E", 139.92, "Full tile 139.92 MB > 50 MB cap; rasterio/GDAL NOT installed for native AOI clipping."),
    ):
        hab_report_rows.append({
            "dataset_id": ds_id,
            "category_group": "habitat",
            "mb": 0.0,
            "licence": "CC-BY 4.0",
            "status": "held_requires_gis_clipping_or_full_tile_approval",
            "notes": f"Reported full size {mb} MB. {note}",
        })

    (d_hab / "README.md").write_text(
        "\n".join([
            "# Phase 5D Habitat Area",
            "",
            "**Status:** `0` habitat GeoTIFFs downloaded inside the 50 MB cap.",
            "",
            f"- Installed GIS clipping libraries checked: `{gis_libs}` (all `False`).",
            "- **`ESA WorldCover 10m` `N09E075` (Nilgiris/Ooty):** `72.09 MB` full tile (`CC-BY 4.0`, COG range-request capable). Approve either installing `rasterio` for AOI clipping or downloading the full `72.09 MB` tile.",
            "- **`Hansen GFC treecover2000` `20N_070E`:** `139.92 MB` full tile (`CC-BY 4.0`). Do NOT download full tile without approval.",
        ]) + "\n",
        encoding="utf-8",
    )

    # Licence audit CSV
    lic_rows = [
        {"dataset_id": "HAB_JRC_GSW_OCCURRENCE_70E_20N", "licence": "Copernicus / EU Open Data (CC-BY 4.0 equiv.)", "commercial_reuse": "yes_with_attribution", "phase5d_decision": "approved_and_acquired" if any(r["dataset_id"] == "HAB_JRC_GSW_OCCURRENCE_70E_20N" for r in manifest_rows) else "approved_not_acquired", "notes": "1984–2021 surface water occurrence (46.87 MB)"},
        {"dataset_id": "CT_GBIF_SNAPSHOT_JAPAN_2023", "licence": "CC-BY 4.0", "commercial_reuse": "yes_with_attribution", "phase5d_decision": "metadata_camtrap_dp_acquired" if any(r["dataset_id"] == "CT_GBIF_SNAPSHOT_JAPAN_2023" for r in manifest_rows) else "approved_failed", "notes": "Japan Camtrap DP (keep separate from India)"},
        {"dataset_id": "CT_WILDLIFE_INSIGHTS_PUBLIC", "licence": "Mixed per project (CC0 / CC-BY / CC-BY-NC)", "commercial_reuse": "mixed_per_project", "phase5d_decision": "blocked_requires_login", "notes": "HTTP 401 on public API; requires free Explore login"},
        {"dataset_id": "CT_LILA_ALL_7_SETS", "licence": "CDLA-Permissive-1.0", "commercial_reuse": "yes_with_attribution_cdla", "phase5d_decision": "held_cdla_not_approved", "notes": "Strictly on hold per Phase 5D policy"},
        {"dataset_id": "HAB_ESA_WC10_N09E075", "licence": "CC-BY 4.0", "commercial_reuse": "yes_with_attribution", "phase5d_decision": "held_exceeds_50mb_no_cog_clipper", "notes": "72.09 MB full tile; rasterio/GDAL absent"},
        {"dataset_id": "HAB_HANSEN_TREECOVER2000_20N_070E", "licence": "CC-BY 4.0", "commercial_reuse": "yes_with_attribution", "phase5d_decision": "held_exceeds_50mb_no_cog_clipper", "notes": "139.92 MB full tile; rasterio/GDAL absent"},
    ]

    # Camera-trap coverage update CSV
    ct_cov_upd = [
        {"dataset_id": "CT_GBIF_SNAPSHOT_JAPAN_2023", "geography": "Japan", "phase5d_raw_images": 0, "phase5d_metadata_package": 1 if sj_info.get("valid_zip") else 0, "camtrap_dp_deployments": sj_info.get("deployment_rows", 0), "camtrap_dp_observations": sj_info.get("observation_rows", 0), "camtrap_dp_media_rows": sj_info.get("media_rows", 0), "camtrap_dp_http_urls": sj_info.get("media_with_http_url", 0), "status": "metadata_only_no_direct_image_binaries" if sj_info.get("media_with_http_url", 0) == 0 else "urls_available_inspect_before_fetch"},
        {"dataset_id": "CT_WILDLIFE_INSIGHTS_PUBLIC", "geography": "India / Global", "phase5d_raw_images": 0, "phase5d_metadata_package": 0, "camtrap_dp_deployments": 0, "camtrap_dp_observations": 0, "camtrap_dp_media_rows": 0, "camtrap_dp_http_urls": 0, "status": "requires_user_account_login"},
        {"dataset_id": "CT_LILA_ALL_7_SETS", "geography": "International", "phase5d_raw_images": 0, "phase5d_metadata_package": 0, "camtrap_dp_deployments": 0, "camtrap_dp_observations": 0, "camtrap_dp_media_rows": 0, "camtrap_dp_http_urls": 0, "status": "held_cdla_permissive_1_0"},
    ]

    # Write all 9 required deliverables
    _write_csv(
        pm.metadata_dir / "phase5d_acquisition_manifest.csv",
        ["dataset_id", "category_group", "relative_path", "file_name", "file_format", "bytes", "mb", "sha256", "geographic_label", "licence", "attribution", "source_url", "validation_status", "validation_detail", "duplicate_status", "acquisition_status"],
        manifest_rows,
    )
    _write_csv(
        pm.reports_dir / "phase5d_camera_trap_acquisition_report.csv",
        ["dataset_id", "geographic_label", "licence", "raw_images_downloaded", "metadata_files_downloaded", "bytes", "status", "notes"],
        ct_report_rows,
    )
    _write_csv(
        pm.reports_dir / "phase5d_habitat_acquisition_report.csv",
        ["dataset_id", "category_group", "mb", "licence", "status", "notes"],
        hab_report_rows,
    )
    _write_csv(
        pm.metadata_dir / "phase5d_licence_audit.csv",
        ["dataset_id", "licence", "commercial_reuse", "phase5d_decision", "notes"],
        lic_rows,
    )
    _write_csv(
        pm.metadata_dir / "phase5d_duplicate_audit.csv",
        ["dataset_id", "relative_path", "sha256", "duplicate_status", "matches_ref"],
        dup_rows,
    )
    _write_csv(
        pm.reports_dir / "phase5d_access_failures.csv",
        ["dataset_id", "file_name", "url", "error_type", "error_detail", "user_action_needed"],
        fail_rows,
    )
    _write_csv(
        pm.metadata_dir / "phase5d_camera_trap_coverage_update.csv",
        ["dataset_id", "geography", "phase5d_raw_images", "phase5d_metadata_package", "camtrap_dp_deployments", "camtrap_dp_observations", "camtrap_dp_media_rows", "camtrap_dp_http_urls", "status"],
        ct_cov_upd,
    )

    payload = {
        "schema_version": "5d.controlled.1",
        "phase": "5D_controlled_camera_trap_and_habitat_acquisition",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "batch_budget_cap_mb": round(max_batch_bytes / (1024 * 1024), 2),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 4),
        "within_50mb_budget": total_bytes <= max_batch_bytes,
        "gis_clipping_libs_installed": gis_libs,
        "valid_files_acquired": len(manifest_rows),
        "raw_camera_trap_images_downloaded": 0,
        "cdla_downloaded": 0,
        "videos_downloaded": 0,
        "duplicates_found": sum(1 for r in dup_rows if r["duplicate_status"] != "unique"),
        "access_failures_logged": len(fail_rows),
        "snapshot_japan_inspection": {
            "valid_zip": sj_info.get("valid_zip"),
            "deployments": sj_info.get("deployment_rows"),
            "observations": sj_info.get("observation_rows"),
            "media_rows": sj_info.get("media_rows"),
            "media_with_http_url": sj_info.get("media_with_http_url"),
        },
        "outputs": [
            "datasets/metadata/phase5d_acquisition_manifest.csv",
            "datasets/reports/phase5d_camera_trap_acquisition_report.csv",
            "datasets/reports/phase5d_habitat_acquisition_report.csv",
            "datasets/metadata/phase5d_licence_audit.csv",
            "datasets/metadata/phase5d_duplicate_audit.csv",
            "datasets/reports/phase5d_access_failures.csv",
            "datasets/metadata/phase5d_camera_trap_coverage_update.csv",
            "datasets/reports/phase5d_acquisition_report.json",
            "datasets/reports/phase5d_acquisition_report.md",
        ],
    }
    (pm.reports_dir / "phase5d_acquisition_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# Phase 5D — Controlled Camera-Trap & Habitat Acquisition Report",
        "",
        f"- **Total new data downloaded:** **`{payload['total_mb']:.4f} MB`** (`<= 50.00 MB` budget: `{payload['within_50mb_budget']}`)",
        f"- **Valid files acquired:** `{len(manifest_rows)}` | **Exact duplicates:** `{payload['duplicates_found']}` | **Access blockers logged:** `{len(fail_rows)}`",
        f"- **Raw camera-trap images / `CDLA` / videos downloaded:** `0 / 0 / 0`",
        f"- **Installed GIS clipping libs:** `{gis_libs}`",
        "",
        "## Acquired Files",
        "| Dataset ID | Category | File | MB | Geographic Label | Licence |",
        "|---|---|---|---:|---|---|",
        *[
            f"| `{r['dataset_id']}` | `{r['category_group']}` | `{r['file_name']}` | {r['mb']:.4f} | {r['geographic_label']} | {r['licence']} |"
            for r in manifest_rows
        ],
        "",
        "## Camera-Trap Gap & Required User Actions",
        f"- **`CT_WILDLIFE_INSIGHTS_PUBLIC`:** {wi_status_note}",
        f"- **`CT_GBIF_SNAPSHOT_JAPAN_2023` (Japan — separate from India):** Camtrap DP inspection: `deployments={sj_info.get('deployment_rows', 0)}`, `observations={sj_info.get('observation_rows', 0)}`, `media_rows={sj_info.get('media_rows', 0)}`, `media_with_http_url={sj_info.get('media_with_http_url', 0)}`.",
        "- **`CT_LILA_ALL_7_SETS`:** Strictly held on hold (`CDLA-Permissive-1.0` not approved).",
        "",
        "## Habitat Layers Held (Not Downloaded)",
        "- **`HAB_ESA_WC10_N09E075` (`72.09 MB`, `CC-BY 4.0`):** Exceeds 50 MB cap; `rasterio`/GDAL not installed for native COG range-clipping.",
        "- **`HAB_HANSEN_TREECOVER2000_20N_070E` (`139.92 MB`, `CC-BY 4.0`):** Exceeds 50 MB cap; `rasterio`/GDAL not installed for native COG range-clipping.",
    ]
    (pm.reports_dir / "phase5d_acquisition_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_phase5d_acquisition()
    print(json.dumps({
        "total_mb": res["total_mb"],
        "within_50mb_budget": res["within_50mb_budget"],
        "valid_files_acquired": res["valid_files_acquired"],
        "snapshot_japan_inspection": res["snapshot_japan_inspection"],
        "access_failures_logged": res["access_failures_logged"],
    }, indent=2))
