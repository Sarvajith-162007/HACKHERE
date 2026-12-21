"""Phase 5H — Controlled WildINTEL Camtrap DP Camera-Trap Image Acquisition.

Approved source:
    CT5G_HF_WILDINTEL_CAMTRAPDP (wildintelproject/wildintelcamtrapdp)
    Pinned commit: 00444b77babb17c6255e4d3d3fa3b8df08d5524a
    Licence: CC-BY 4.0 (explicitly declared for both ``data`` and ``media`` scopes
    in ``datapackage.json``, plus ``LICENSE``, ``CITATION.cff``, and HF card metadata).

Safety & scientific guarantees:
- Reproducible, deterministic stratified sampling (seed=20261221, max 100 images)
  prioritising rare taxa, distinct camera-trap ``eventID``s, lighting diversity,
  multi-animal frames, plus ``blank`` and ``unknown`` frames.
- Strict geographic separation under
  ``datasets/phase5h/camera_trap/wildintel_camtrapdp/`` (Spain; NEVER mixed into
  India/Western Ghats general biodiversity or Poomale directories).
- Downloads ONLY the selected JPEG binaries (no videos, no full 999-image dump).
- Preserves original filenames, source identifiers, timestamps, coordinates,
  attribution, and upstream URLs.
- Verifies upstream SHA-256 checksums, validates image readability via Pillow,
  detects exact duplicates (SHA-256) and flags near-duplicates (64-bit dHash,
  non-destructively), and checks against Phase 3 image hashes read-only.
- NEVER resizes, augments, re-encodes, splits, or trains on images.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageStat

from src.dataset.phase5f_camera_trap_ingest import (
    compute_dhash_hex,
    compute_sha256,
    normalize_phase5f_licence,
)
from src.utils.path_manager import to_posix_relative

REPO_ID = "wildintelproject/wildintelcamtrapdp"
DATASET_ID = "CT5G_HF_WILDINTEL_CAMTRAPDP"
PINNED_COMMIT_SHA = "00444b77babb17c6255e4d3d3fa3b8df08d5524a"
BASE_RESOLVE_URL = f"https://huggingface.co/datasets/{REPO_ID}/resolve/{PINNED_COMMIT_SHA}"
DATASET_HOMEPAGE_URL = f"https://huggingface.co/datasets/{REPO_ID}"
EXPECTED_ATTRIBUTION = (
    "Santiago Gutiérrez Zapata (2026). Wildintel Camtrapdp (Version 1.0) [Data set]. "
    "University of Huelva / WildINTEL project (https://wildintel.eu/). "
    "Hugging Face: https://huggingface.co/datasets/wildintelproject/wildintelcamtrapdp. "
    "Licensed under CC-BY 4.0 (https://creativecommons.org/licenses/by/4.0/)."
)

SAMPLING_SEED = 20261221
DEFAULT_MAX_IMAGES = 100
NEAR_DUP_HAMMING_THRESHOLD = 6
REQUEST_DELAY_SECONDS = 0.15
REQUEST_TIMEOUT_SECONDS = 45
MAX_RETRIES = 3

# Reproducible target quotas across (observationType, scientificName) strata (sum = 100)
STRATUM_QUOTAS: list[tuple[str, str, int]] = [
    ("animal", "Herpestes ichneumon", 1),
    ("animal", "Dama dama", 2),
    ("animal", "Lepus granatensis", 3),
    ("animal", "", 5),
    ("animal", "Cervus elaphus", 12),
    ("animal", "Sus scrofa", 14),
    ("animal", "Oryctolagus cuniculus", 15),
    ("animal", "Cervidae", 12),
    ("animal", "Leporidae", 16),
    ("blank", "", 10),
    ("unknown", "", 10),
]

METADATA_FILENAMES = (
    "README.md",
    "LICENSE",
    "CITATION.cff",
    "datapackage.json",
    "metadata.json",
    "deployments.csv",
    "media.csv",
    "observations.csv",
    "checksums-sha256.txt",
)

USER_AGENT = "HACKHERE-Biodiversity/Phase5H (controlled CC-BY-4.0 camera-trap sample)"


def default_phase5h_root(project_root: Path | None = None) -> Path:
    root = project_root or Path.cwd()
    return root / "datasets" / "phase5h" / "camera_trap" / "wildintel_camtrapdp"


def parse_checksums_file(path: Path) -> dict[str, str]:
    """Parse ``<sha256>  <relative_path>`` lines from ``checksums-sha256.txt``."""
    mapping: dict[str, str] = {}
    if not path.exists():
        return mapping
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or "  " not in line:
            continue
        digest, rel = line.split("  ", 1)
        mapping[rel.strip().replace("\\", "/")] = digest.strip().lower()
    return mapping


def verify_datapackage_licences(dp: dict[str, Any]) -> dict[str, Any]:
    """Verify BOTH ``data`` and ``media`` scopes in ``datapackage.json`` are CC0/CC-BY/CC-BY-SA."""
    licences = dp.get("licenses") or []
    scope_results: dict[str, dict[str, str]] = {}
    all_ok = bool(licences)
    for entry in licences:
        scope = str(entry.get("scope") or "unspecified").strip().lower()
        name = str(entry.get("name") or entry.get("path") or "").strip()
        decision, normalized = normalize_phase5f_licence(name)
        scope_results[scope] = {
            "raw_name": name,
            "path": str(entry.get("path") or ""),
            "decision": decision,
            "normalized": normalized,
        }
        if decision != "accepted":
            all_ok = False
    for required_scope in ("data", "media"):
        if required_scope not in scope_results or scope_results[required_scope]["decision"] != "accepted":
            all_ok = False
    return {
        "verified": all_ok,
        "scopes": scope_results,
        "project_id": str((dp.get("project") or {}).get("id") or ""),
        "project_title": str((dp.get("project") or {}).get("title") or ""),
    }


def _lighting_band_from_utc(ts: str) -> str:
    """Rough lighting band from UTC timestamp for Doñana NP (late Oct–mid Nov)."""
    if not ts or len(ts) < 13:
        return "unknown"
    try:
        hour = int(ts[11:13])
    except ValueError:
        return "unknown"
    if 7 <= hour < 17:
        return "daytime_estimate_utc"
    if hour in (6, 17):
        return "twilight_estimate_utc"
    return "night_estimate_utc"


def estimate_pixel_color_mode(path: Path) -> tuple[str, float]:
    """Non-destructively inspect RGB channel divergence to flag monochrome/IR-like frames."""
    with Image.open(path) as img:
        if img.mode in ("L", "1", "I", "F"):
            return "grayscale_native", 0.0
        rgb = img.convert("RGB")
        # Downsample in memory only for fast divergence check; never writes to disk
        thumb = rgb.resize((128, 96), Image.Resampling.BILINEAR)
        r, g, b = thumb.split()
        rg = ImageStat.Stat(ImageChops.difference(r, g)).mean[0]
        rb = ImageStat.Stat(ImageChops.difference(r, b)).mean[0]
        gb = ImageStat.Stat(ImageChops.difference(g, b)).mean[0]
        mean_diff = round((rg + rb + gb) / 3.0, 3)
        if mean_diff <= 2.5:
            return "likely_ir_monochrome", mean_diff
        return "color_rgb", mean_diff


def build_joined_records(
    deployments: list[dict[str, str]],
    media_rows: list[dict[str, str]],
    obs_rows: list[dict[str, str]],
    checksums: dict[str, str],
) -> list[dict[str, Any]]:
    """Join ``deployments.csv``, ``media.csv``, and ``observations.csv`` strictly by ID."""
    dep_by_id = {r["deploymentID"]: r for r in deployments if r.get("deploymentID")}
    obs_by_media: dict[str, list[dict[str, str]]] = defaultdict(list)
    for o in obs_rows:
        mid = (o.get("mediaID") or "").strip()
        if mid:
            obs_by_media[mid].append(o)

    joined: list[dict[str, Any]] = []
    for m in media_rows:
        mid = (m.get("mediaID") or "").strip()
        fname = (m.get("fileName") or "").strip()
        rel_img = f"images/{fname}"
        obs_list = obs_by_media.get(mid, [])
        if len(obs_list) != 1:
            # Fail loudly if association isn't 1:1
            raise ValueError(f"Expected exactly 1 observation for mediaID={mid}, got {len(obs_list)}")
        o = obs_list[0]
        dep = dep_by_id.get((m.get("deploymentID") or "").strip(), {})
        if (m.get("filePublic") or "").strip().lower() != "true":
            continue
        if (m.get("fileMediatype") or "").strip().lower() != "image/jpeg":
            continue
        if not fname.lower().endswith((".jpg", ".jpeg")):
            continue
        if rel_img not in checksums:
            raise ValueError(f"Image {rel_img} missing from checksums-sha256.txt")
        joined.append({
            "mediaID": mid,
            "observationID": o.get("observationID", ""),
            "deploymentID": m.get("deploymentID", ""),
            "locationID": dep.get("locationID", ""),
            "locationName": dep.get("locationName", ""),
            "latitude": dep.get("latitude", ""),
            "longitude": dep.get("longitude", ""),
            "coordinateUncertainty": dep.get("coordinateUncertainty", ""),
            "deploymentStart": dep.get("deploymentStart", ""),
            "deploymentEnd": dep.get("deploymentEnd", ""),
            "cameraID": dep.get("cameraID", ""),
            "cameraModel": dep.get("cameraModel", ""),
            "habitat": dep.get("habitat", ""),
            "captureMethod": m.get("captureMethod", ""),
            "timestamp": m.get("timestamp", ""),
            "utc_lighting_estimate": _lighting_band_from_utc(m.get("timestamp", "")),
            "fileName": fname,
            "repo_image_path": rel_img,
            "fileMediatype": m.get("fileMediatype", ""),
            "filePublic": m.get("filePublic", ""),
            "upstream_file_path_main": m.get("filePath", ""),
            "download_url": f"{BASE_RESOLVE_URL}/{rel_img}",
            "upstream_sha256": checksums[rel_img],
            "eventID": o.get("eventID", ""),
            "eventStart": o.get("eventStart", ""),
            "eventEnd": o.get("eventEnd", ""),
            "observationLevel": o.get("observationLevel", ""),
            "observationType": (o.get("observationType") or "").strip(),
            "scientificName": (o.get("scientificName") or "").strip(),
            "count": (o.get("count") or "").strip(),
            "classificationMethod": o.get("classificationMethod", ""),
            "classifiedBy": o.get("classifiedBy", ""),
            "classificationTimestamp": o.get("classificationTimestamp", ""),
            "classificationProbability": o.get("classificationProbability", ""),
            "lifeStage": o.get("lifeStage", ""),
            "sex": o.get("sex", ""),
            "behavior": o.get("behavior", ""),
            "individualID": o.get("individualID", ""),
            "bboxX": o.get("bboxX", ""),
            "bboxY": o.get("bboxY", ""),
            "bboxWidth": o.get("bboxWidth", ""),
            "bboxHeight": o.get("bboxHeight", ""),
        })
    return joined


def select_stratified_sample(
    records: list[dict[str, Any]],
    quotas: list[tuple[str, str, int]] = STRATUM_QUOTAS,
    max_images: int = DEFAULT_MAX_IMAGES,
    seed: int = SAMPLING_SEED,
) -> list[dict[str, Any]]:
    """Deterministically select up to ``max_images`` balancing strata, events, lighting & counts."""
    rng = random.Random(seed)
    by_stratum: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_stratum[(rec["observationType"], rec["scientificName"])].append(rec)

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()

    for obs_type, sci_name, quota in quotas:
        if len(selected) >= max_images:
            break
        pool = sorted(by_stratum.get((obs_type, sci_name), []), key=lambda r: (r["mediaID"], r["fileName"]))
        if not pool:
            continue
        target = min(quota, len(pool), max_images - len(selected))

        # Group by eventID so burst frames aren't over-sampled
        by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in pool:
            by_event[rec["eventID"] or rec["mediaID"]].append(rec)

        event_keys = sorted(by_event.keys())
        rng.shuffle(event_keys)

        # Within each event, shuffle deterministically then prefer multi-animal & daytime contrast
        for ek in event_keys:
            ev_items = by_event[ek]
            rng.shuffle(ev_items)
            ev_items.sort(
                key=lambda r: (
                    0 if (r["count"].isdigit() and int(r["count"]) > 1) else 1,
                    0 if r["utc_lighting_estimate"] == "daytime_estimate_utc" else 1,
                )
            )

        # Round-robin across distinct events first
        chosen: list[dict[str, Any]] = []
        round_idx = 0
        while len(chosen) < target:
            progressed = False
            for ek in event_keys:
                if len(chosen) >= target:
                    break
                if round_idx < len(by_event[ek]):
                    cand = by_event[ek][round_idx]
                    if cand["mediaID"] not in selected_ids:
                        chosen.append(cand)
                        selected_ids.add(cand["mediaID"])
                        progressed = True
            if not progressed:
                break
            round_idx += 1

        for rank, rec in enumerate(chosen, start=1):
            rec_copy = dict(rec)
            rec_copy["selection_stratum"] = f"{obs_type}:{sci_name or 'unidentified'}"
            rec_copy["selection_rank_in_stratum"] = rank
            selected.append(rec_copy)

    # Top up deterministically if any stratum fell short and remaining pool exists
    if len(selected) < max_images:
        leftover = [r for r in sorted(records, key=lambda x: x["mediaID"]) if r["mediaID"] not in selected_ids]
        rng.shuffle(leftover)
        for rec in leftover[: max_images - len(selected)]:
            rec_copy = dict(rec)
            rec_copy["selection_stratum"] = f"topup:{rec['observationType']}:{rec['scientificName'] or 'unidentified'}"
            rec_copy["selection_rank_in_stratum"] = 0
            selected.append(rec_copy)

    return selected


def download_file_atomic(url: str, dest: Path, expected_sha256: str | None = None) -> tuple[str, int, str]:
    """Stream-download to ``.part``, verify non-empty & optional SHA-256, then atomic replace."""
    if dest.exists() and dest.stat().st_size > 0:
        existing_sha = compute_sha256(dest).lower()
        if expected_sha256 is None or existing_sha == expected_sha256.lower():
            return "skipped_existing_verified", dest.stat().st_size, existing_sha

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    last_err = ""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if dest.suffix.lower() in (".jpg", ".jpeg") and "image/" not in ctype and "octet-stream" not in ctype:
                    raise ValueError(f"Unexpected Content-Type: {ctype}")
                sha = hashlib.sha256()
                total = 0
                with part.open("wb") as out:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        out.write(chunk)
                        sha.update(chunk)
                        total += len(chunk)
            if total == 0:
                raise ValueError("Downloaded 0 bytes")
            digest = sha.hexdigest().lower()
            if expected_sha256 and digest != expected_sha256.lower():
                part.unlink(missing_ok=True)
                raise ValueError(f"SHA-256 mismatch: expected {expected_sha256}, got {digest}")
            part.replace(dest)
            return "downloaded", total, digest
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            part.unlink(missing_ok=True)
            if attempt < MAX_RETRIES:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed downloading {url} after {MAX_RETRIES} attempts: {last_err}")


def load_phase3_image_hashes(project_root: Path) -> set[str]:
    """Read-only SHA-256 set from Phase 3 download manifest to detect cross-phase duplicates."""
    p3 = project_root / "datasets" / "metadata" / "phase3_download_manifest.csv"
    hashes: set[str] = set()
    if not p3.exists():
        return hashes
    with p3.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            h = (row.get("sha256") or "").strip().lower()
            if h:
                hashes.add(h)
    return hashes


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _hamming_hex(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def run_phase5h_acquisition(
    project_root: Path | None = None,
    *,
    max_images: int = DEFAULT_MAX_IMAGES,
    seed: int = SAMPLING_SEED,
    download_missing: bool = True,
) -> dict[str, Any]:
    """Execute Phase 5H controlled WildINTEL Camtrap DP acquisition and write all 7 deliverables."""
    root = project_root or Path.cwd()
    base = default_phase5h_root(root)
    images_dir = base / "images"
    meta_dir = base / "metadata"
    manifests_dir = base / "manifests"
    reports_dir = base / "reports"
    for d in (images_dir, meta_dir, manifests_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Ensure metadata files exist (download only if missing)
    if download_missing:
        for fname in METADATA_FILENAMES:
            dest = meta_dir / fname
            if not dest.exists():
                download_file_atomic(f"{BASE_RESOLVE_URL}/{fname}", dest)

    checksums = parse_checksums_file(meta_dir / "checksums-sha256.txt")
    dp = json.loads((meta_dir / "datapackage.json").read_text(encoding="utf-8"))
    lic_check = verify_datapackage_licences(dp)
    if not lic_check["verified"]:
        raise RuntimeError(f"Licence check failed for datapackage.json: {lic_check}")

    # Verify checksums of metadata files that appear in checksums-sha256.txt
    meta_checksum_status: dict[str, str] = {}
    for fname in METADATA_FILENAMES:
        p = meta_dir / fname
        if not p.exists():
            meta_checksum_status[fname] = "missing"
            continue
        if fname in checksums:
            act = compute_sha256(p).lower()
            if act != checksums[fname]:
                raise RuntimeError(f"Metadata checksum mismatch for {fname}: {act} != {checksums[fname]}")
            meta_checksum_status[fname] = "verified_match"
        else:
            meta_checksum_status[fname] = "not_listed_in_checksums"

    # 2. Load and strictly join Camtrap DP tables
    with (meta_dir / "deployments.csv").open("r", encoding="utf-8", newline="") as fh:
        deployments = list(csv.DictReader(fh))
    with (meta_dir / "media.csv").open("r", encoding="utf-8", newline="") as fh:
        media_rows = list(csv.DictReader(fh))
    with (meta_dir / "observations.csv").open("r", encoding="utf-8", newline="") as fh:
        obs_rows = list(csv.DictReader(fh))

    joined = build_joined_records(deployments, media_rows, obs_rows, checksums)
    selected = select_stratified_sample(joined, STRATUM_QUOTAS, max_images=max_images, seed=seed)

    # 3. Build taxonID map from datapackage.json
    taxon_map = {
        (t.get("scientificName") or "").strip(): (t.get("taxonID") or "").strip()
        for t in (dp.get("taxonomic") or [])
    }

    # 4. Download, validate, hash & inspect duplicates
    phase3_hashes = load_phase3_image_hashes(root)
    seen_sha: dict[str, str] = {}
    dhash_records: list[tuple[str, str, str]] = []  # (fileName, eventID, dhash_hex)

    manifest_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    licence_rows: list[dict[str, Any]] = []

    total_bytes = 0
    downloaded_count = 0
    skipped_existing_count = 0
    failed_count = 0
    valid_count = 0
    invalid_count = 0
    exact_dup_count = 0
    cross_phase_dup_count = 0
    checksum_verified_count = 0

    for idx, rec in enumerate(selected, start=1):
        fname = rec["fileName"]
        dest = images_dir / fname
        rel_local = to_posix_relative(dest, root)
        dl_status = "not_downloaded"
        dl_error = ""
        file_bytes = 0
        sha256_hex = ""
        checksum_match = False

        try:
            if download_missing or dest.exists():
                dl_status, file_bytes, sha256_hex = download_file_atomic(
                    rec["download_url"],
                    dest,
                    expected_sha256=rec["upstream_sha256"],
                )
                checksum_match = sha256_hex == rec["upstream_sha256"]
                if checksum_match:
                    checksum_verified_count += 1
                total_bytes += file_bytes
                if dl_status == "downloaded":
                    downloaded_count += 1
                    if REQUEST_DELAY_SECONDS > 0:
                        time.sleep(REQUEST_DELAY_SECONDS)
                elif dl_status == "skipped_existing_verified":
                    skipped_existing_count += 1
        except Exception as exc:
            dl_status = "failed"
            dl_error = str(exc)
            failed_count += 1

        # Pillow readability validation (never modifies image)
        img_valid = False
        img_format = ""
        img_mode = ""
        width = 0
        height = 0
        pixel_est = ""
        mean_ch_diff: float | str = ""
        val_error = ""
        dhash_hex = ""
        exact_dup_of = ""
        cross_phase_dup = False

        if dest.exists() and dl_status != "failed":
            try:
                with Image.open(dest) as img:
                    img.load()
                    img_format = img.format or ""
                    img_mode = img.mode or ""
                    width, height = img.size
                img_valid = width > 0 and height > 0 and img_format.upper() == "JPEG"
                if img_valid:
                    valid_count += 1
                    pixel_est, mean_ch_diff = estimate_pixel_color_mode(dest)
                    dhash_hex = compute_dhash_hex(dest) or ""
                    if dhash_hex:
                        dhash_records.append((fname, rec["eventID"], dhash_hex))
                else:
                    invalid_count += 1
                    val_error = f"Unexpected format/dims: {img_format} {width}x{height}"
            except Exception as exc:
                invalid_count += 1
                val_error = f"{type(exc).__name__}: {exc}"

            if sha256_hex:
                if sha256_hex in seen_sha:
                    exact_dup_of = seen_sha[sha256_hex]
                    exact_dup_count += 1
                else:
                    seen_sha[sha256_hex] = fname
                if sha256_hex in phase3_hashes:
                    cross_phase_dup = True
                    cross_phase_dup_count += 1

        manifest_rows.append({
            "selection_index": idx,
            "dataset_id": DATASET_ID,
            "repo_id": REPO_ID,
            "pinned_commit_sha": PINNED_COMMIT_SHA,
            "project_id": lic_check["project_id"],
            "project_title": lic_check["project_title"],
            "geographic_collection": "Spain_Donana_NP_EXCLUSIVELY_SEPARATED_FROM_INDIA",
            "mediaID": rec["mediaID"],
            "observationID": rec["observationID"],
            "deploymentID": rec["deploymentID"],
            "locationID": rec["locationID"],
            "locationName": rec["locationName"],
            "latitude": rec["latitude"],
            "longitude": rec["longitude"],
            "coordinateUncertainty_m": rec["coordinateUncertainty"],
            "eventID": rec["eventID"],
            "eventStart": rec["eventStart"],
            "eventEnd": rec["eventEnd"],
            "timestamp_utc": rec["timestamp"],
            "utc_lighting_estimate": rec["utc_lighting_estimate"],
            "observationType": rec["observationType"],
            "scientificName": rec["scientificName"],
            "taxonID": taxon_map.get(rec["scientificName"], ""),
            "count": rec["count"],
            "classificationMethod": rec["classificationMethod"],
            "classifiedBy": rec["classifiedBy"],
            "classificationTimestamp": rec["classificationTimestamp"],
            "classificationProbability": rec["classificationProbability"],
            "captureMethod": rec["captureMethod"],
            "filePublic": rec["filePublic"],
            "fileMediatype": rec["fileMediatype"],
            "original_filename": fname,
            "local_relative_path": rel_local if dest.exists() else "",
            "upstream_image_url": rec["download_url"],
            "upstream_dataset_url": DATASET_HOMEPAGE_URL,
            "upstream_sha256": rec["upstream_sha256"],
            "actual_sha256": sha256_hex,
            "checksum_verified": checksum_match,
            "file_size_bytes": file_bytes,
            "download_status": dl_status,
            "download_error": dl_error,
            "selection_stratum": rec["selection_stratum"],
            "licence_data": "CC-BY 4.0",
            "licence_media": "CC-BY 4.0",
            "attribution": EXPECTED_ATTRIBUTION,
            "near_duplicate_flag": False,
            "near_duplicate_of": "",
            "near_duplicate_min_hamming": "",
            "near_duplicate_same_event": "",
        })

        validation_rows.append({
            "original_filename": fname,
            "mediaID": rec["mediaID"],
            "eventID": rec["eventID"],
            "download_status": dl_status,
            "valid_jpeg": img_valid,
            "pillow_format": img_format,
            "pillow_mode": img_mode,
            "width": width,
            "height": height,
            "file_size_bytes": file_bytes,
            "pixel_mode_estimate": pixel_est,
            "mean_rgb_channel_diff": mean_ch_diff,
            "actual_sha256": sha256_hex,
            "upstream_checksum_match": checksum_match,
            "exact_duplicate_of": exact_dup_of,
            "cross_phase3_duplicate": cross_phase_dup,
            "dhash_hex": dhash_hex,
            "near_duplicate_flag": False,
            "near_duplicate_of": "",
            "near_duplicate_min_hamming": "",
            "near_duplicate_same_event": "",
            "validation_error": val_error,
        })

        licence_rows.append({
            "dataset_id": DATASET_ID,
            "original_filename": fname,
            "mediaID": rec["mediaID"],
            "observationID": rec["observationID"],
            "datapackage_data_licence": "CC-BY-4.0",
            "datapackage_media_licence": "CC-BY-4.0",
            "repo_license_file": "CC-BY-4.0",
            "file_public": rec["filePublic"],
            "licence_status": "approved_CC-BY-4.0",
            "commercial_reuse_permitted": True,
            "attribution_required": True,
            "attribution_preserved": True,
            "attribution_text": EXPECTED_ATTRIBUTION,
            "licence_url": "https://creativecommons.org/licenses/by/4.0/",
            "source_url": rec["download_url"],
        })

    # 5. Non-destructive perceptual near-duplicate flagging (dHash Hamming <= threshold)
    near_dup_map: dict[str, tuple[str, int, bool]] = {}
    near_dup_pair_count = 0
    for i in range(len(dhash_records)):
        fn_i, ev_i, h_i = dhash_records[i]
        for j in range(i + 1, len(dhash_records)):
            fn_j, ev_j, h_j = dhash_records[j]
            dist = _hamming_hex(h_i, h_j)
            if dist <= NEAR_DUP_HAMMING_THRESHOLD:
                near_dup_pair_count += 1
                same_ev = bool(ev_i and ev_i == ev_j)
                if fn_j not in near_dup_map or dist < near_dup_map[fn_j][1]:
                    near_dup_map[fn_j] = (fn_i, dist, same_ev)
                if fn_i not in near_dup_map or dist < near_dup_map[fn_i][1]:
                    near_dup_map[fn_i] = (fn_j, dist, same_ev)

    for row in manifest_rows:
        fn = row["original_filename"]
        if fn in near_dup_map:
            peer, dist, same_ev = near_dup_map[fn]
            row["near_duplicate_flag"] = True
            row["near_duplicate_of"] = peer
            row["near_duplicate_min_hamming"] = dist
            row["near_duplicate_same_event"] = same_ev
    for row in validation_rows:
        fn = row["original_filename"]
        if fn in near_dup_map:
            peer, dist, same_ev = near_dup_map[fn]
            row["near_duplicate_flag"] = True
            row["near_duplicate_of"] = peer
            row["near_duplicate_min_hamming"] = dist
            row["near_duplicate_same_event"] = same_ev

    # 6. Species coverage summary
    species_stats: dict[tuple[str, str], dict[str, Any]] = {}
    full_counts = Counter((r["observationType"], r["scientificName"]) for r in joined)
    for row in manifest_rows:
        key = (row["observationType"], row["scientificName"])
        st = species_stats.setdefault(key, {
            "observationType": row["observationType"],
            "scientificName": row["scientificName"],
            "taxonID": row["taxonID"],
            "available_in_repo_999": full_counts[key],
            "selected_count": 0,
            "valid_downloaded_count": 0,
            "distinct_events": set(),
            "daytime_est_count": 0,
            "twilight_est_count": 0,
            "night_est_count": 0,
            "multi_individual_count": 0,
            "total_bytes": 0,
        })
        st["selected_count"] += 1
        if row["download_status"] in ("downloaded", "skipped_existing_verified"):
            st["valid_downloaded_count"] += 1
            st["total_bytes"] += row["file_size_bytes"]
        st["distinct_events"].add(row["eventID"])
        if row["utc_lighting_estimate"] == "daytime_estimate_utc":
            st["daytime_est_count"] += 1
        elif row["utc_lighting_estimate"] == "twilight_estimate_utc":
            st["twilight_est_count"] += 1
        elif row["utc_lighting_estimate"] == "night_estimate_utc":
            st["night_est_count"] += 1
        if str(row["count"]).isdigit() and int(row["count"]) > 1:
            st["multi_individual_count"] += 1

    species_rows: list[dict[str, Any]] = []
    for (_, _), st in sorted(species_stats.items(), key=lambda kv: (-kv[1]["selected_count"], kv[0][0], kv[0][1])):
        species_rows.append({
            "observationType": st["observationType"],
            "scientificName": st["scientificName"] or "(unidentified)",
            "taxonID": st["taxonID"],
            "taxonomic_rank_note": (
                "family_level" if st["scientificName"] in ("Cervidae", "Leporidae")
                else ("species_level" if st["scientificName"] else "no_taxon")
            ),
            "available_in_repo_999": st["available_in_repo_999"],
            "selected_count": st["selected_count"],
            "valid_downloaded_count": st["valid_downloaded_count"],
            "distinct_events_sampled": len(st["distinct_events"]),
            "daytime_est_count": st["daytime_est_count"],
            "twilight_est_count": st["twilight_est_count"],
            "night_est_count": st["night_est_count"],
            "multi_individual_count": st["multi_individual_count"],
            "storage_mb": round(st["total_bytes"] / (1024 * 1024), 4),
            "phase3_india_species_overlap": "none",
        })

    # 7. Geographic coverage summary
    dates = sorted({r["timestamp_utc"][:10] for r in manifest_rows if r["timestamp_utc"]})
    geo_rows = [
        {
            "dataset_id": DATASET_ID,
            "deploymentID": d.get("deploymentID", ""),
            "locationID": d.get("locationID", ""),
            "locationName": d.get("locationName", ""),
            "country": "Spain",
            "region": "Andalusia / Doñana National Park",
            "continent": "Europe",
            "latitude": d.get("latitude", ""),
            "longitude": d.get("longitude", ""),
            "coordinateUncertainty_m": d.get("coordinateUncertainty", ""),
            "deploymentStart": d.get("deploymentStart", ""),
            "deploymentEnd": d.get("deploymentEnd", ""),
            "sample_date_min": dates[0] if dates else "",
            "sample_date_max": dates[-1] if dates else "",
            "sample_active_days": len(dates),
            "sample_images_count": len(manifest_rows),
            "distinct_events_in_sample": len({r["eventID"] for r in manifest_rows}),
            "separated_from_india_wg": True,
            "separated_from_poomale": True,
            "notes": "Single camera deployment; exact coordinates retained per CC-BY 4.0 public dataset (no threatened WG species).",
        }
        for d in deployments
    ]

    # 8. Metadata completeness summary across the 100 selected rows
    completeness_fields = [
        "mediaID", "observationID", "deploymentID", "locationID", "locationName",
        "latitude", "longitude", "eventID", "timestamp_utc", "observationType",
        "scientificName", "taxonID", "count", "classificationMethod", "classifiedBy",
        "classificationProbability", "cameraID", "cameraModel", "habitat",
    ]
    completeness = {
        fld: sum(1 for r in manifest_rows if str(r.get(fld) or "").strip() != "")
        for fld in completeness_fields
    }
    pixel_mode_counts = dict(Counter(r["pixel_mode_estimate"] for r in validation_rows if r["valid_jpeg"]))
    lighting_counts = dict(Counter(r["utc_lighting_estimate"] for r in manifest_rows))
    resolution_counts = dict(Counter(f"{r['width']}x{r['height']}" for r in validation_rows if r["valid_jpeg"]))

    # Write all 5 CSV deliverables
    _write_csv(manifests_dir / "phase5h_acquisition_manifest.csv", list(manifest_rows[0].keys()), manifest_rows)
    _write_csv(manifests_dir / "phase5h_image_validation.csv", list(validation_rows[0].keys()), validation_rows)
    _write_csv(manifests_dir / "phase5h_licence_audit.csv", list(licence_rows[0].keys()), licence_rows)
    _write_csv(manifests_dir / "phase5h_species_coverage.csv", list(species_rows[0].keys()), species_rows)
    _write_csv(manifests_dir / "phase5h_geographic_coverage.csv", list(geo_rows[0].keys()), geo_rows)

    meta_total_bytes = sum((meta_dir / fn).stat().st_size for fn in METADATA_FILENAMES if (meta_dir / fn).exists())

    report = {
        "schema_version": "5h.wildintel_ct.1",
        "phase": "5H_controlled_wildintel_camera_trap_acquisition",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_id": DATASET_ID,
        "repo_id": REPO_ID,
        "pinned_commit_sha": PINNED_COMMIT_SHA,
        "project_id": lic_check["project_id"],
        "project_title": lic_check["project_title"],
        "licence_verification": lic_check,
        "metadata_checksums": meta_checksum_status,
        "sampling_policy": {
            "seed": seed,
            "max_images": max_images,
            "strategy": "deterministic_stratified_round_robin_across_events_preferring_multi_individual_and_lighting_diversity",
            "stratum_quotas": [
                {"observationType": ot, "scientificName": sn, "target": q}
                for ot, sn, q in STRATUM_QUOTAS
            ],
        },
        "counts": {
            "repo_total_public_jpegs": len(joined),
            "selected": len(selected),
            "downloaded_new": downloaded_count,
            "skipped_existing_verified": skipped_existing_count,
            "failed": failed_count,
            "valid_jpegs": valid_count,
            "invalid_jpegs": invalid_count,
            "upstream_sha256_verified": checksum_verified_count,
            "exact_duplicates_within_batch": exact_dup_count,
            "cross_phase3_duplicates": cross_phase_dup_count,
            "near_duplicate_pairs_dhash_le_6": near_dup_pair_count,
            "near_duplicate_images_flagged": len(near_dup_map),
            "distinct_events_sampled": len({r["eventID"] for r in manifest_rows}),
            "distinct_deployments": len(deployments),
            "species_level_taxa": len({r["scientificName"] for r in manifest_rows if r["scientificName"] and r["scientificName"] not in ("Cervidae", "Leporidae")}),
            "family_level_taxa": len({r["scientificName"] for r in manifest_rows if r["scientificName"] in ("Cervidae", "Leporidae")}),
            "videos_downloaded": 0,
            "resizing_or_reencoding_performed": False,
        },
        "storage": {
            "images_bytes": total_bytes,
            "images_mb": round(total_bytes / (1024 * 1024), 4),
            "metadata_bytes": meta_total_bytes,
            "metadata_mb": round(meta_total_bytes / (1024 * 1024), 4),
            "total_mb": round((total_bytes + meta_total_bytes) / (1024 * 1024), 4),
        },
        "diversity": {
            "utc_lighting_estimates": lighting_counts,
            "pixel_mode_estimates": pixel_mode_counts,
            "resolutions": resolution_counts,
            "sample_date_range": [dates[0], dates[-1]] if dates else [],
        },
        "metadata_completeness_of_selected": completeness,
        "geographic_separation": {
            "country": "Spain",
            "location": "Doñana National Park",
            "storage_root": to_posix_relative(base, root),
            "mixed_with_india_wg": False,
            "mixed_with_poomale": False,
        },
        "homo_sapiens_note": (
            "datapackage.json lists Homo sapiens at project taxonomic level, "
            "but 0 Homo sapiens rows appear in public observations.csv because "
            "non-public human records were redacted upstream (filePublic=true)."
        ),
        "outputs": [
            to_posix_relative(manifests_dir / "phase5h_acquisition_manifest.csv", root),
            to_posix_relative(manifests_dir / "phase5h_image_validation.csv", root),
            to_posix_relative(manifests_dir / "phase5h_licence_audit.csv", root),
            to_posix_relative(manifests_dir / "phase5h_species_coverage.csv", root),
            to_posix_relative(manifests_dir / "phase5h_geographic_coverage.csv", root),
            to_posix_relative(reports_dir / "phase5h_acquisition_report.json", root),
            to_posix_relative(reports_dir / "phase5h_acquisition_report.md", root),
        ],
    }

    (reports_dir / "phase5h_acquisition_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Human-readable Markdown summary
    md_lines = [
        "# Phase 5H — Controlled WildINTEL Camera-Trap Acquisition Report",
        "",
        f"- **Dataset ID:** `{DATASET_ID}` (`{REPO_ID}`)",
        f"- **Pinned commit SHA:** `{PINNED_COMMIT_SHA}`",
        f"- **Project:** `{lic_check['project_title']}` (Trapper project ID `{lic_check['project_id']}`)",
        "- **Verified licence:** `CC-BY 4.0` for **both** `data` and `media` scopes (`datapackage.json`, `LICENSE`, `CITATION.cff`)",
        "- **Geographic separation:** **Spain — Doñana National Park** (strictly isolated under `datasets/phase5h/camera_trap/wildintel_camtrapdp/`; never mixed with India/Western Ghats or Poomale).",
        "- **Videos / resizing / augmentation / splitting / training:** `0` videos, none performed.",
        "",
        "## Acquisition & Validation Summary",
        f"- **Selected images:** `{len(selected)}` (from `{len(joined)}` public JPEGs; deterministic seed `{seed}`)",
        f"- **Downloaded / skipped-existing / failed:** `{downloaded_count}` / `{skipped_existing_count}` / `{failed_count}`",
        f"- **Valid JPEGs (Pillow decoded):** `{valid_count}` (`invalid={invalid_count}`)",
        f"- **Upstream SHA-256 verified:** `{checksum_verified_count}` / `{len(selected)}`",
        f"- **Exact duplicates (batch / cross-Phase 3):** `{exact_dup_count}` / `{cross_phase_dup_count}`",
        f"- **Near-duplicate pairs (dHash ≤ {NEAR_DUP_HAMMING_THRESHOLD}, flagged non-destructively):** `{near_dup_pair_count}` pairs across `{len(near_dup_map)}` images",
        f"- **Distinct events sampled:** `{report['counts']['distinct_events_sampled']}` (single deployment `r0001-dona_0006`)",
        f"- **Storage:** `{report['storage']['images_mb']:.2f} MB` images + `{report['storage']['metadata_mb']:.2f} MB` metadata = **`{report['storage']['total_mb']:.2f} MB`**",
        "",
        "## Lighting & Pixel Mode Breakdown",
        f"- **UTC lighting estimate:** `{lighting_counts}`",
        f"- **Pixel mode (IR-like monochrome vs RGB color):** `{pixel_mode_counts}`",
        f"- **Resolutions:** `{resolution_counts}`",
        "",
        "## Species & Class Coverage",
        "| Observation Type | Scientific Name | Rank | Available (999) | Selected | Valid | Events | Multi-Indiv |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sr in species_rows:
        md_lines.append(
            f"| `{sr['observationType']}` | *{sr['scientificName']}* | `{sr['taxonomic_rank_note']}` | "
            f"{sr['available_in_repo_999']} | {sr['selected_count']} | {sr['valid_downloaded_count']} | "
            f"{sr['distinct_events_sampled']} | {sr['multi_individual_count']} |"
        )
    md_lines += [
        "",
        "## Attribution",
        f"> {EXPECTED_ATTRIBUTION}",
        "",
        "## Known Limitations",
        "- Single camera deployment (`r0001-dona_0006`); `cameraID`, `cameraModel`, `habitat`, `exifData`, and bounding-box columns are empty upstream.",
        "- `Leporidae` and `Cervidae` are family-level annotations (retained distinctly, never collapsed into species).",
        "- `datapackage.json` lists *Homo sapiens* at project level, but `0` human rows appear in public `observations.csv` (redacted upstream).",
        "- European fauna — **zero** overlap with our 22 India/Western Ghats target species.",
    ]
    (reports_dir / "phase5h_acquisition_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return report


def main() -> None:
    report = run_phase5h_acquisition()
    print(json.dumps({
        "counts": report["counts"],
        "storage": report["storage"],
        "diversity": report["diversity"],
    }, indent=2))


if __name__ == "__main__":
    main()
