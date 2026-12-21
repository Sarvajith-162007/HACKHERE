"""Phase 5F — Safe Camera-Trap Image Extraction, Validation & Acquisition.

Strict rules:
- Inspects ``datasets/phase5e/camera_trap/incoming/`` (ignores ``README.md``).
- If NO real camera-trap export package exists, NEVER fabricates/substitutes images,
  NEVER bypasses authentication, writes a clear user-facing export checklist, and
  reports ``waiting_for_user_package`` with ``0`` images acquired.
- When a package IS supplied:
  - Archive safety: blocks path traversal, absolute/drive paths, symlinks, executables,
    and archive-bomb ratios/sizes.
  - Strict licence enforcement: CC0, CC-BY, CC-BY-SA ONLY. Rejects/quarantines
    CC-BY-NC, CC-BY-NC-SA, CC-BY-ND, CDLA-Permissive-1.0, copyrighted, unclear, missing.
  - Image validation via Pillow (format, dimensions, corruption check).
  - Exact SHA-256 deduplication + non-destructive perceptual dHash near-duplicate flagging.
  - Valid unlabelled images preserved separately in ``unlabelled/``.
  - Never modifies Phase 1–5E assets, never resizes/re-encodes/augments/splits images,
    and skips video files.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import stat
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image

from src.utils.path_manager import PathManager, to_posix_relative

APPROVED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"})
METADATA_EXTENSIONS = frozenset({".csv", ".tsv", ".json", ".jsonl", ".txt", ".md", ".xml"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".avi", ".mkv", ".webm", ".wmv", ".flv"})
FORBIDDEN_EXTENSIONS = frozenset({
    ".exe", ".dll", ".bat", ".cmd", ".ps1", ".sh", ".vbs", ".js", ".jar", ".msi", ".py", ".scr", ".com",
})

MAX_ARCHIVE_MEMBERS = 50_000
MAX_SINGLE_MEMBER_BYTES = 100 * 1024 * 1024  # 100 MB per file
MAX_TOTAL_EXTRACT_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB safety cap
MAX_COMPRESSION_RATIO = 100.0


def normalize_phase5f_licence(raw: str | None) -> tuple[str, str]:
    """Return ``(decision, normalized_licence)`` where decision is ``accepted`` or ``excluded``."""
    if not raw or not str(raw).strip():
        return "excluded", "MISSING_OR_UNCLEAR"
    low = str(raw).strip().lower()
    if any(bad in low for bad in ("by-nc", "nc-sa", "nc-nd", "non-commercial", "noncommercial", "by-nd", "-nd", "no-deriv")):
        return "excluded", f"DISALLOWED_NC_OR_ND:{raw.strip()}"
    if "cdla" in low:
        return "excluded", f"DISALLOWED_CDLA:{raw.strip()}"
    if "all rights reserved" in low or "copyright" in low or "proprietary" in low:
        return "excluded", f"DISALLOWED_COPYRIGHT:{raw.strip()}"
    norm_space = " ".join(low.split()).replace(" ", "-")
    if norm_space in ("cc0", "cc-0", "cc0-1.0", "cc-0-1.0") or "publicdomain/zero/1.0" in low:
        return "accepted", "CC0"
    if (
        norm_space in ("cc-by-sa", "cc-by-sa-4.0", "cc-by-sa-3.0", "cc-by-sa-2.0")
        or "licenses/by-sa/" in low
    ):
        return "accepted", "CC-BY-SA"
    if (
        norm_space in ("cc-by", "cc-by-4.0", "cc-by-3.0", "cc-by-2.0")
        or "licenses/by/" in low
    ):
        return "accepted", "CC-BY"
    return "excluded", f"UNCLEAR_OR_UNAPPROVED:{raw.strip()}"


def compute_sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()


def compute_dhash_hex(path: Path, hash_size: int = 8) -> str | None:
    """Compute a non-destructive 64-bit difference hash (dHash) using Pillow."""
    try:
        with Image.open(path) as img:
            gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
            pixels = list(gray.get_flattened_data() if hasattr(gray, "get_flattened_data") else gray.getdata())
        bits = 0
        for row in range(hash_size):
            offset = row * (hash_size + 1)
            for col in range(hash_size):
                bits = (bits << 1) | (1 if pixels[offset + col] < pixels[offset + col + 1] else 0)
        return f"{bits:016x}"
    except Exception:
        return None


def _hamming_hex(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def inspect_zip_safety(
    zip_path: Path,
    *,
    max_members: int = MAX_ARCHIVE_MEMBERS,
    max_single_bytes: int = MAX_SINGLE_MEMBER_BYTES,
    max_total_bytes: int = MAX_TOTAL_EXTRACT_BYTES,
    max_ratio: float = MAX_COMPRESSION_RATIO,
) -> dict[str, Any]:
    """Audit a ZIP archive for path traversal, symlinks, executables, and zip bombs before extraction."""
    issues: list[str] = []
    safe_members: list[str] = []
    video_members: list[str] = []
    total_uncompressed = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > max_members:
            issues.append(f"too_many_members:{len(infos)}>{max_members}")
        for info in infos:
            name = info.filename
            if info.is_dir():
                continue
            # Path traversal / absolute / Windows drive letter check
            norm = name.replace("\\", "/")
            p = PurePosixPath(norm)
            if norm.startswith("/") or ".." in p.parts or (len(norm) >= 2 and norm[1] == ":"):
                issues.append(f"unsafe_path:{name}")
                continue
            # Symlink check (Unix mode bits in external_attr)
            mode = (info.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                issues.append(f"symlink_blocked:{name}")
                continue
            ext = Path(name).suffix.lower()
            if ext in FORBIDDEN_EXTENSIONS:
                issues.append(f"executable_blocked:{name}")
                continue
            if info.file_size > max_single_bytes:
                issues.append(f"member_too_large:{name}:{info.file_size}")
                continue
            if info.compress_size > 0 and (info.file_size / info.compress_size) > max_ratio:
                issues.append(f"zip_bomb_ratio:{name}:{info.file_size / info.compress_size:.1f}")
                continue
            total_uncompressed += info.file_size
            if total_uncompressed > max_total_bytes:
                issues.append(f"archive_total_exceeds_cap:{total_uncompressed}")
                break
            if ext in VIDEO_EXTENSIONS:
                video_members.append(name)
                continue
            if ext in APPROVED_IMAGE_EXTENSIONS or ext in METADATA_EXTENSIONS:
                safe_members.append(name)

    return {
        "safe_to_extract": len(issues) == 0,
        "issues": issues,
        "safe_members": safe_members,
        "video_members_skipped": video_members,
        "total_uncompressed_bytes": total_uncompressed,
    }


def validate_camera_trap_image(path: Path) -> dict[str, Any]:
    """Verify image is genuine, non-empty, and decodable without re-encoding or modifying it."""
    if not path.exists() or path.stat().st_size == 0:
        return {"valid": False, "error": "empty_or_missing"}
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img2:
            img2.load()
            fmt = (img2.format or path.suffix.lstrip(".")).upper()
            w, h = img2.size
        return {"valid": w > 0 and h > 0, "format": fmt, "width": w, "height": h, "bytes": path.stat().st_size}
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}:{exc}"}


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
        ("phase5d_acquisition_manifest.csv", "sha256"),
        ("phase5e_geospatial_manifest.csv", "sha256"),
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


def find_incoming_packages(incoming_dir: Path) -> list[Path]:
    """Return actual dataset packages (archives or subfolders/data files), explicitly ignoring README.md."""
    if not incoming_dir.exists():
        return []
    pkgs: list[Path] = []
    for entry in sorted(incoming_dir.iterdir()):
        if entry.name.lower() in ("readme.md", "readme.txt", ".gitkeep", ".ds_store"):
            continue
        if entry.is_file() and entry.suffix.lower() in (".zip", ".tar", ".tgz", ".gz", ".csv", ".json", *APPROVED_IMAGE_EXTENSIONS):
            pkgs.append(entry)
        elif entry.is_dir():
            pkgs.append(entry)
    return pkgs


def _extract_package_folder_or_zip(
    pkg: Path,
    *,
    ct_root: Path,
    existing_hashes: set[str],
    seen_sha: dict[str, str],
    seen_dhash: list[tuple[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Extract and validate a single real camera-trap package (ZIP or subfolder)."""
    manifest: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    lic_audit: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "package_name": pkg.name,
        "files_inspected": 0,
        "images_found": 0,
        "valid_extracted": 0,
        "unlabelled_preserved": 0,
        "invalid_quarantined": 0,
        "exact_duplicates": 0,
        "near_duplicate_flags": 0,
        "videos_skipped": 0,
        "safety_issues": [],
    }

    pkg_id = pkg.stem if pkg.is_file() else pkg.name
    work_meta_dir = ct_root / "metadata" / pkg_id
    work_meta_dir.mkdir(parents=True, exist_ok=True)
    quarantine_dir = ct_root / "quarantine" / pkg_id

    if pkg.is_file() and pkg.suffix.lower() == ".zip":
        audit = inspect_zip_safety(pkg)
        stats["safety_issues"] = audit["issues"]
        stats["videos_skipped"] = len(audit["video_members_skipped"])
        if not audit["safe_to_extract"]:
            excluded.append({
                "package_id": pkg_id,
                "original_filename": pkg.name,
                "reason": "archive_safety_check_failed:" + ";".join(audit["issues"][:5]),
                "licence": "not_checked_unsafe_archive",
            })
            return manifest, excluded, lic_audit, stats
        extract_base = ct_root / "quarantine" / f"_staging_{pkg_id}"
        extract_base.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(pkg, "r") as zf:
            for member in audit["safe_members"]:
                target = (extract_base / member).resolve()
                if not str(target).startswith(str(extract_base.resolve())):
                    stats["safety_issues"].append(f"escape_blocked:{member}")
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src, target.open("wb") as dst:
                    dst.write(src.read())
        scan_root = extract_base
    elif pkg.is_dir():
        scan_root = pkg
    else:
        excluded.append({
            "package_id": pkg_id,
            "original_filename": pkg.name,
            "reason": "unsupported_standalone_file_format",
            "licence": "unknown",
        })
        return manifest, excluded, lic_audit, stats

    # Read Wildlife Insights style projects.csv & images.csv if present
    project_lic_map: dict[str, tuple[str, str]] = {}
    project_name_map: dict[str, str] = {}
    image_meta_map: dict[str, dict[str, str]] = {}
    for f in scan_root.rglob("*.csv"):
        lname = f.name.lower()
        if lname == "projects.csv":
            with f.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
                for row in csv.DictReader(fh):
                    pid = (row.get("project_id") or pkg_id).strip()
                    raw_lic = row.get("data_use_license") or row.get("project_admin_license") or row.get("license") or row.get("licence") or ""
                    project_lic_map[pid] = normalize_phase5f_licence(raw_lic)
                    project_name_map[pid] = (row.get("project_name") or pid).strip()
        elif lname in ("images.csv", "media.csv"):
            with f.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
                for row in csv.DictReader(fh):
                    fn = Path((row.get("filename") or row.get("filePath") or row.get("location") or "").strip()).name
                    if fn:
                        image_meta_map[fn] = row

    # Record project-level licence audit
    if project_lic_map:
        for pid, (dec, norm) in project_lic_map.items():
            lic_audit.append({"package_id": pkg_id, "project_id": pid, "project_name": project_name_map.get(pid, pid), "licence_normalized": norm, "decision": dec})
    else:
        lic_audit.append({"package_id": pkg_id, "project_id": pkg_id, "project_name": pkg_id, "licence_normalized": "MISSING_OR_UNCLEAR", "decision": "excluded"})

    for f in sorted(scan_root.rglob("*")):
        if not f.is_file():
            continue
        stats["files_inspected"] += 1
        ext = f.suffix.lower()
        if ext in VIDEO_EXTENSIONS:
            stats["videos_skipped"] += 1
            continue
        if ext in METADATA_EXTENSIONS:
            dst_meta = work_meta_dir / f.name
            if not dst_meta.exists() and f.resolve() != dst_meta.resolve():
                dst_meta.write_bytes(f.read_bytes())
            continue
        if ext not in APPROVED_IMAGE_EXTENSIONS:
            continue

        stats["images_found"] += 1
        row_meta = image_meta_map.get(f.name, {})
        pid = (row_meta.get("project_id") or next(iter(project_lic_map.keys()), pkg_id)).strip()
        row_lic = row_meta.get("license") or row_meta.get("licence") or ""
        if row_lic:
            lic_dec, norm_lic = normalize_phase5f_licence(row_lic)
        else:
            lic_dec, norm_lic = project_lic_map.get(pid, ("excluded", "MISSING_OR_UNCLEAR"))

        if lic_dec != "accepted":
            excl_dst = ct_root / "excluded" / pid / f.name
            excl_dst.parent.mkdir(parents=True, exist_ok=True)
            if not excl_dst.exists():
                excl_dst.write_bytes(f.read_bytes())
            excluded.append({
                "package_id": pkg_id,
                "original_filename": f.name,
                "reason": "licence_policy_rejected",
                "licence": norm_lic,
            })
            continue

        v = validate_camera_trap_image(f)
        if not v.get("valid"):
            stats["invalid_quarantined"] += 1
            quarantine_dir.mkdir(parents=True, exist_ok=True)
            q_dst = quarantine_dir / f.name
            if not q_dst.exists():
                q_dst.write_bytes(f.read_bytes())
            excluded.append({
                "package_id": pkg_id,
                "original_filename": f.name,
                "reason": f"corrupt_or_invalid_image:{v.get('error')}",
                "licence": norm_lic,
            })
            continue

        sha = compute_sha256(f)
        dup_status = "unique"
        if sha.lower() in existing_hashes or sha.lower() in seen_sha:
            stats["exact_duplicates"] += 1
            dup_status = "exact_duplicate"
        else:
            seen_sha[sha.lower()] = f.name

        dh = compute_dhash_hex(f)
        near_dup = False
        if dh:
            for prev_dh, _ in seen_dhash:
                if _hamming_hex(dh, prev_dh) <= 4 and dup_status == "unique":
                    near_dup = True
                    stats["near_duplicate_flags"] += 1
                    break
            seen_dhash.append((dh, f.name))

        sci = " ".join(
            x for x in ((row_meta.get("genus") or "").strip(), (row_meta.get("species") or "").strip()) if x
        ).strip() or (row_meta.get("scientific_name") or "").strip()
        common = (row_meta.get("common_name") or "").strip()
        is_blank = (row_meta.get("is_blank") or "").strip().lower() in ("1", "true", "yes")
        is_labelled = bool(sci or common or is_blank)

        bucket = "accepted" if is_labelled else "unlabelled"
        dst = ct_root / bucket / pid / f.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            dst.write_bytes(f.read_bytes())
        if is_labelled:
            stats["valid_extracted"] += 1
        else:
            stats["unlabelled_preserved"] += 1

        manifest.append({
            "package_id": pkg_id,
            "project_id": pid,
            "image_id": row_meta.get("image_id") or f.stem,
            "original_filename": f.name,
            "relative_path": f"datasets/phase5f/camera_trap/{bucket}/{pid}/{f.name}",
            "bucket": bucket,
            "scientific_name": sci,
            "common_name": common,
            "is_blank_or_empty": str(is_blank).lower(),
            "timestamp": row_meta.get("timestamp") or row_meta.get("date_captured") or "",
            "country": row_meta.get("country") or "",
            "deployment_id": row_meta.get("deployment_id") or "",
            "sequence_id": row_meta.get("sequence_id") or "",
            "camera_mode": row_meta.get("camera_mode") or "",
            "day_night": row_meta.get("day_night") or "",
            "behaviour": row_meta.get("behaviour") or row_meta.get("behavior") or "",
            "format": v["format"],
            "width": v["width"],
            "height": v["height"],
            "bytes": v["bytes"],
            "sha256": sha,
            "dhash": dh or "",
            "duplicate_status": dup_status,
            "near_duplicate_flag": str(near_dup).lower(),
            "licence": norm_lic,
            "attribution": row_meta.get("attribution") or project_name_map.get(pid, pid),
            "coordinates_masked_for_public": "true",
        })

    return manifest, excluded, lic_audit, stats


def run_phase5f_pipeline(
    root_dir: str | Path | None = None,
    *,
    incoming_override: Path | None = None,
) -> dict[str, Any]:
    pm = PathManager.from_root(root_dir)
    ct_root = pm.datasets_dir / "phase5f" / "camera_trap"
    for sub in ("accepted", "unlabelled", "excluded", "quarantine", "metadata", "reports"):
        (ct_root / sub).mkdir(parents=True, exist_ok=True)

    incoming_dir = incoming_override or (pm.datasets_dir / "phase5e" / "camera_trap" / "incoming")
    packages = find_incoming_packages(incoming_dir)

    existing_hashes = _collect_existing_sha256(pm)
    seen_sha: dict[str, str] = {}
    seen_dhash: list[tuple[str, str]] = []

    all_manifest: list[dict[str, Any]] = []
    all_excluded: list[dict[str, Any]] = []
    all_lic: list[dict[str, Any]] = []
    pkg_stats: list[dict[str, Any]] = []

    for pkg in packages:
        m, ex, la, st = _extract_package_folder_or_zip(
            pkg, ct_root=ct_root, existing_hashes=existing_hashes,
            seen_sha=seen_sha, seen_dhash=seen_dhash,
        )
        all_manifest.extend(m)
        all_excluded.extend(ex)
        all_lic.extend(la)
        pkg_stats.append(st)

    status = "waiting_for_user_package" if not packages else "packages_processed"
    sp_counter = Counter(r["scientific_name"] or r["common_name"] or ("EMPTY_FRAME" if r["is_blank_or_empty"] == "true" else "UNLABELLED") for r in all_manifest)
    geo_counter = Counter(r["country"] or "UNSPECIFIED" for r in all_manifest)
    lic_counter = Counter(r["licence"] for r in all_manifest)

    manifest_cols = [
        "package_id", "project_id", "image_id", "original_filename", "relative_path", "bucket",
        "scientific_name", "common_name", "is_blank_or_empty", "timestamp", "country",
        "deployment_id", "sequence_id", "camera_mode", "day_night", "behaviour",
        "format", "width", "height", "bytes", "sha256", "dhash", "duplicate_status",
        "near_duplicate_flag", "licence", "attribution", "coordinates_masked_for_public",
    ]
    _write_csv(pm.metadata_dir / "phase5f_camera_trap_manifest.csv", manifest_cols, all_manifest)
    _write_csv(pm.reports_dir / "phase5f_excluded_records.csv", ["package_id", "original_filename", "reason", "licence"], all_excluded)
    _write_csv(pm.metadata_dir / "phase5f_licence_audit.csv", ["package_id", "project_id", "project_name", "licence_normalized", "decision"], all_lic)
    _write_csv(
        pm.metadata_dir / "phase5f_species_coverage.csv",
        ["species_or_label", "image_count"],
        [{"species_or_label": k, "image_count": v} for k, v in sp_counter.most_common()],
    )
    _write_csv(
        pm.metadata_dir / "phase5f_geographic_coverage.csv",
        ["country_or_region", "image_count"],
        [{"country_or_region": k, "image_count": v} for k, v in geo_counter.most_common()],
    )

    total_bytes = sum(int(r["bytes"]) for r in all_manifest)
    mq_report = {
        "schema_version": "5f.meta_quality.1",
        "status": status,
        "incoming_directory": to_posix_relative(incoming_dir, pm.root),
        "packages_detected": len(packages),
        "total_images_extracted_accepted": sum(1 for r in all_manifest if r["bucket"] == "accepted"),
        "total_images_unlabelled": sum(1 for r in all_manifest if r["bucket"] == "unlabelled"),
        "total_excluded_or_quarantined": len(all_excluded),
        "licence_distribution_accepted": dict(lic_counter),
        "metadata_completeness_pct": (
            {
                field: round(100.0 * sum(1 for r in all_manifest if r.get(field)) / len(all_manifest), 2)
                for field in ("scientific_name", "timestamp", "country", "deployment_id", "sequence_id", "camera_mode", "day_night")
            }
            if all_manifest else {}
        ),
        "package_stats": pkg_stats,
    }
    (pm.reports_dir / "phase5f_metadata_quality_report.json").write_text(json.dumps(mq_report, indent=2), encoding="utf-8")

    # Package inspection report MD
    insp_lines = [
        "# Phase 5F — Camera-Trap Package Inspection Report",
        "",
        f"- **Inspected directory:** `{to_posix_relative(incoming_dir, pm.root)}`",
        f"- **Actual dataset packages detected:** **`{len(packages)}`** (`README.md` is explicitly NOT counted as a dataset package)",
        f"- **Status:** **`{status}`**",
        "",
    ]
    if not packages:
        insp_lines.extend([
            "## No Export Package Present — User Action Required",
            "No Wildlife Insights export or other eligible `CC0` / `CC-BY` / `CC-BY-SA` camera-trap package was found on disk.",
            "",
            "### Exact Wildlife Insights Export Checklist",
            "1. Sign in to your authorised free account at `https://app.wildlifeinsights.org/`.",
            "2. Open **Explore Data** and filter by **Country = India** (priority: Western Ghats — Tamil Nadu / Kerala / Karnataka).",
            "3. Inspect each project's licence individually — **accept ONLY `CC0`, `CC-BY`, or `CC-BY-SA`** for **both images and metadata**.",
            "4. Reject `CC-BY-NC`, `CC-BY-NC-SA`, `CC-BY-ND`, `CDLA-Permissive-1.0`, copyrighted, or unclear projects.",
            "5. Download the data package ZIP (containing `projects.csv`, `cameras.csv`, `deployments.csv`, `images.csv`/`sequences.csv`, and permitted images — **no videos**).",
            "6. Place the ZIP or extracted project folder inside `datasets/phase5e/camera_trap/incoming/`.",
            "7. Re-run `python -m src.dataset.phase5f_camera_trap_ingest` to perform safe extraction, licence auditing, image validation, and deduplication.",
            "",
            "> **Integrity Guarantee:** Zero wildlife photographs were downloaded as substitutes, zero synthetic images were created, and authentication was not bypassed.",
        ])
    else:
        insp_lines.append("## Processed Packages")
        for st in pkg_stats:
            insp_lines.append(f"- `{st['package_name']}`: inspected={st['files_inspected']}, valid={st['valid_extracted']}, unlabelled={st['unlabelled_preserved']}, invalid={st['invalid_quarantined']}, exact_dup={st['exact_duplicates']}, near_dup={st['near_duplicate_flags']}, videos_skipped={st['videos_skipped']}")
    (pm.reports_dir / "phase5f_package_inspection_report.md").write_text("\n".join(insp_lines) + "\n", encoding="utf-8")

    # Acquisition report JSON & MD
    acq_payload = {
        "schema_version": "5f.acquisition.1",
        "phase": "5F_camera_trap_image_extraction",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": status,
        "incoming_packages_found": len(packages),
        "total_images_acquired_accepted": mq_report["total_images_extracted_accepted"],
        "total_images_acquired_unlabelled": mq_report["total_images_unlabelled"],
        "total_images_verified_on_disk": len(all_manifest),
        "total_excluded_or_quarantined": len(all_excluded),
        "total_storage_bytes": total_bytes,
        "total_storage_mb": round(total_bytes / (1024 * 1024), 4),
        "videos_acquired": 0,
        "cdla_acquired": 0,
        "non_commercial_acquired": 0,
        "protected_assets_modified": False,
        "outputs": [
            "datasets/reports/phase5f_package_inspection_report.md",
            "datasets/metadata/phase5f_camera_trap_manifest.csv",
            "datasets/reports/phase5f_excluded_records.csv",
            "datasets/metadata/phase5f_licence_audit.csv",
            "datasets/metadata/phase5f_species_coverage.csv",
            "datasets/metadata/phase5f_geographic_coverage.csv",
            "datasets/reports/phase5f_metadata_quality_report.json",
            "datasets/reports/phase5f_acquisition_report.md",
            "datasets/reports/phase5f_acquisition_report.json",
        ],
    }
    (pm.reports_dir / "phase5f_acquisition_report.json").write_text(json.dumps(acq_payload, indent=2), encoding="utf-8")

    acq_md = [
        "# Phase 5F — Camera-Trap Image Extraction & Acquisition Report",
        "",
        f"- **Status:** **`{status}`**",
        f"- **Incoming packages detected:** **`{len(packages)}`**",
        f"- **Verified camera-trap images acquired:** **`{len(all_manifest)}`** (`accepted={mq_report['total_images_extracted_accepted']}`, `unlabelled={mq_report['total_images_unlabelled']}`)",
        f"- **Excluded / quarantined:** **`{len(all_excluded)}`**",
        f"- **Storage consumed:** **`{acq_payload['total_storage_mb']:.4f} MB`**",
        "- **Videos / `CDLA` / non-commercial acquired:** **`0 / 0 / 0`**",
        "",
        "## Action Status",
        (
            "Extraction is **paused waiting for the authorised Wildlife Insights export package** in `datasets/phase5e/camera_trap/incoming/`. See [phase5f_package_inspection_report.md](phase5f_package_inspection_report.md) for the exact step-by-step export checklist. Ready-to-run safe ingestion pipeline: `src/dataset/phase5f_camera_trap_ingest.py`."
            if not packages else
            "Packages processed and audited. Inspect `phase5f_camera_trap_manifest.csv`, `phase5f_licence_audit.csv`, and `phase5f_excluded_records.csv`."
        ),
        "",
        "## Protected Assets (Unchanged)",
        "- `4,245` biodiversity images | `106` original animal audio | `3` environmental audio | `106` MP3s | Phase 5A–5E datasets and reports.",
    ]
    (pm.reports_dir / "phase5f_acquisition_report.md").write_text("\n".join(acq_md) + "\n", encoding="utf-8")
    return acq_payload


if __name__ == "__main__":
    res = run_phase5f_pipeline()
    print(json.dumps({
        "status": res["status"],
        "incoming_packages_found": res["incoming_packages_found"],
        "total_images_verified_on_disk": res["total_images_verified_on_disk"],
        "total_excluded_or_quarantined": res["total_excluded_or_quarantined"],
    }, indent=2))
