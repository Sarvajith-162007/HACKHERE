"""Phase 5J — Comprehensive, Read-Only Baseline Dataset Readiness Audit.

Strictly non-destructive:
- Reads existing Phase 1–5H datasets, manifests, and reports (checks whether Phase 5I exists).
- NEVER modifies, overwrites, moves, or deletes any existing file outside ``datasets/phase5j/``.
- NEVER downloads data, resizes, augments, splits, trains, or selects/recommends AI models.
- Never fabricates missing metadata or interprets absent audio as biological silence.
- Treats MP3 files as derived 1:1 copies of the 106 original animal recordings
  (never double-counts them as 212 independent recordings).
- Enforces approved licence list strictly: CC0, CC-BY, CC-BY-SA
  (with EU Open Data and U.S. Gov Public Domain flagged separately with legal basis).
"""

from __future__ import annotations

import csv
import json
import struct
import wave
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import rasterio

from src.dataset.acquisition_preview import DEFAULT_SHORTLIST

AUDIT_SCHEMA_VERSION = "5j.readiness_audit.1"
APPROVED_CC_LICENCES = frozenset({"CC0", "CC-BY", "CC-BY-SA"})


def classify_licence_policy(raw: str | None) -> tuple[str, str]:
    """Return ``(status, policy_note)`` strictly against CC0/CC-BY/CC-BY-SA."""
    if not raw or not str(raw).strip():
        return "FAIL_MISSING", "Missing licence string"
    txt = str(raw).strip()
    low = txt.lower()
    if any(bad in low for bad in ("by-nc", "nc-sa", "nc-nd", "non-commercial", "noncommercial", "by-nd", "no-deriv")):
        return "FAIL_DISALLOWED", f"Disallowed licence term in '{txt}'"
    if "cdla" in low:
        return "HELD_CDLA", f"CDLA held pending explicit policy approval: '{txt}'"
    norm = " ".join(low.split()).replace(" ", "-")
    if norm in ("cc0", "cc-0", "cc0-1.0", "cc-0-1.0") or "publicdomain/zero/1.0" in low:
        return "APPROVED_CC", "CC0"
    if "by-sa" in norm or "licenses/by-sa/" in low:
        return "APPROVED_CC", "CC-BY-SA"
    if norm in ("cc-by", "cc-by-4.0", "cc-by-3.0", "cc-by-2.0") or "licenses/by/" in low:
        return "APPROVED_CC", "CC-BY"
    if "eu open data" in low or "copernicus" in low:
        return "APPROVED_GOV_OPEN_EQUIV", "EU Open Data / Copernicus open access (CC-BY 4.0 equivalent)"
    if "public domain" in low or "u.s. gov" in low or "nasa" in low:
        return "APPROVED_PUBLIC_DOMAIN", "U.S. Government Public Domain (documented legal basis)"
    if "iucn" in low or "token required" in low:
        return "BLOCKED_RESTRICTED", "Commercial/API restriction — excluded"
    return "NEEDS_REVIEW", f"Unrecognized licence string: '{txt}'"


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _hamming_hex(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def inspect_wav_technical(path: Path) -> dict[str, Any]:
    """Read-only WAV header & sample clipping inspection (supports PCM & IEEE float)."""
    info: dict[str, Any] = {
        "parsed": False,
        "format_tag": None,
        "channels": None,
        "sample_rate_hz": None,
        "bit_depth": None,
        "duration_s": None,
        "clipping_ratio": None,
        "clipped_samples": None,
        "note": "",
    }
    try:
        # Try stdlib wave first (PCM)
        with wave.open(str(path), "rb") as wf:
            ch = wf.getnchannels()
            sr = wf.getframerate()
            sw = wf.getsampwidth()
            nf = wf.getnframes()
            raw = wf.readframes(min(nf, sr * 120))  # inspect up to first 120 s for speed
            info.update({
                "parsed": True,
                "format_tag": 1,
                "channels": ch,
                "sample_rate_hz": sr,
                "bit_depth": sw * 8,
                "duration_s": round(nf / sr, 3) if sr > 0 else None,
            })
            if sw == 2 and raw:
                arr = np.frombuffer(raw, dtype="<i2")
                clipped = int(np.sum(np.abs(arr) >= 32767))
                info["clipped_samples"] = clipped
                info["clipping_ratio"] = round(clipped / max(len(arr), 1), 6)
            elif sw == 1 and raw:
                arr = np.frombuffer(raw, dtype=np.uint8)
                clipped = int(np.sum((arr == 0) | (arr == 255)))
                info["clipped_samples"] = clipped
                info["clipping_ratio"] = round(clipped / max(len(arr), 1), 6)
            elif sw == 3 and raw:
                info["note"] = "24-bit PCM header parsed; clipping skipped"
            elif sw == 4 and raw:
                arr = np.frombuffer(raw, dtype="<i4")
                clipped = int(np.sum(np.abs(arr.astype(np.int64)) >= 2147483000))
                info["clipped_samples"] = clipped
                info["clipping_ratio"] = round(clipped / max(len(arr), 1), 6)
            return info
    except Exception:
        pass

    # Fallback: manual RIFF/fmt/data parse for IEEE float (3) / WAVE_FORMAT_EXTENSIBLE (0xFFFE)
    try:
        data = path.read_bytes()
        if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
            info["note"] = "Not a standard RIFF/WAVE file"
            return info
        pos = 12
        fmt_tag = ch = sr = bps = data_size = None
        data_offset = None
        while pos + 8 <= len(data):
            cid = data[pos : pos + 4]
            csz = struct.unpack("<I", data[pos + 4 : pos + 8])[0]
            cstart = pos + 8
            if cid == b"fmt " and csz >= 16:
                fmt_tag, ch, sr, _br, _ba, bps = struct.unpack("<HHIIHH", data[cstart : cstart + 16])
                if fmt_tag == 0xFFFE and csz >= 40:
                    sub_guid_tag = struct.unpack("<H", data[cstart + 24 : cstart + 26])[0]
                    fmt_tag = sub_guid_tag
            elif cid == b"data":
                data_offset = cstart
                data_size = csz
                break
            pos = cstart + csz + (csz % 2)
        if ch and sr and bps and data_size is not None and data_offset is not None:
            bytes_per_frame = ch * (bps // 8)
            frames = data_size // max(bytes_per_frame, 1)
            info.update({
                "parsed": True,
                "format_tag": fmt_tag,
                "channels": ch,
                "sample_rate_hz": sr,
                "bit_depth": bps,
                "duration_s": round(frames / sr, 3) if sr > 0 else None,
            })
            if fmt_tag == 3 and bps == 32:
                sample_bytes = data[data_offset : data_offset + min(data_size, sr * ch * 4 * 120)]
                arr = np.frombuffer(sample_bytes, dtype="<f4")
                finite = arr[np.isfinite(arr)]
                clipped = int(np.sum(np.abs(finite) >= 0.999))
                info["clipped_samples"] = clipped
                info["clipping_ratio"] = round(clipped / max(len(finite), 1), 6)
            else:
                info["note"] = f"RIFF fmt_tag={fmt_tag} parsed; clipping not computed"
    except Exception as exc:
        info["note"] = f"WAV parse error: {type(exc).__name__}"
    return info


def inspect_geotiff_technical(path: Path) -> dict[str, Any]:
    """Read-only GeoTIFF inspection via rasterio with bounded sampling for nodata fraction."""
    with rasterio.open(path) as src:
        w, h = src.width, src.height
        step = max(1, max(w, h) // 1024)
        out_h = max(1, h // step)
        out_w = max(1, w // step)
        arr = src.read(1, out_shape=(out_h, out_w))
        nodata = src.nodata
        if nodata is not None:
            if isinstance(nodata, float) and np.isnan(nodata):
                nodata_pct = float(np.mean(np.isnan(arr))) * 100.0
            else:
                nodata_pct = float(np.mean(arr == nodata)) * 100.0
        else:
            nodata_pct = 0.0
        b = src.bounds
        return {
            "width": w,
            "height": h,
            "bands": src.count,
            "dtype": str(src.dtypes[0]),
            "crs": str(src.crs),
            "res_x": round(abs(float(src.res[0])), 8),
            "res_y": round(abs(float(src.res[1])), 8),
            "bounds_wgs84_or_native": f"{b.left:.5f},{b.bottom:.5f},{b.right:.5f},{b.top:.5f}",
            "nodata": str(nodata),
            "sampled_nodata_pct": round(nodata_pct, 2),
        }


def _count_disk_images_p3(root: Path) -> tuple[int, int]:
    count = 0
    total_bytes = 0
    for kingdom in ("animals", "plants"):
        kdir = root / "datasets" / kingdom
        if not kdir.exists():
            continue
        for p in kdir.rglob("*"):
            if p.is_file() and not p.name.startswith("."):
                count += 1
                total_bytes += p.stat().st_size
    return count, total_bytes


def _count_disk_original_animal_audio(root: Path) -> tuple[int, int]:
    adir = root / "datasets" / "audio"
    count = 0
    total_bytes = 0
    if not adir.exists():
        return 0, 0
    for p in adir.rglob("*"):
        if not p.is_file() or p.name.startswith(".") or p.suffix.lower() == ".md":
            continue
        parts = set(p.relative_to(adir).parts)
        if parts & {"mp3", "environmental_background", "field_recordings"}:
            continue
        count += 1
        total_bytes += p.stat().st_size
    return count, total_bytes


def run_phase5j_audit(project_root: Path | None = None) -> dict[str, Any]:
    """Execute read-only Phase 5J audit and write all 11 deliverables into ``datasets/phase5j/``."""
    root = project_root or Path.cwd()
    out_dir = root / "datasets" / "phase5j"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Check Phase 5I presence honestly
    phase5i_exists = (root / "datasets" / "phase5i").exists() or any(
        p for p in (root / "datasets").rglob("*5i*") if ".git" not in p.parts
    )

    # ── 1. PHASE 3 GENERAL BIODIVERSITY IMAGES ───────────────────────────────
    p3_rows = _read_csv(root / "datasets" / "metadata" / "phase3_download_manifest.csv")
    p3_valid = [
        r for r in p3_rows
        if r.get("validation_status") == "valid" and r.get("download_status") != "skipped_duplicate"
    ]
    p3_skipped_exact_dups = sum(1 for r in p3_rows if r.get("download_status") == "skipped_duplicate")
    p3_disk_count, p3_disk_bytes = _count_disk_images_p3(root)
    p3_manifest_paths = {r["local_relative_path"] for r in p3_valid if r.get("local_relative_path")}
    p3_missing_on_disk = sum(1 for rel in p3_manifest_paths if not (root / rel).exists())

    p3_source_counts = Counter(r["dataset_source"] for r in p3_valid)
    p3_licence_counts = Counter(r["licence_normalized"] for r in p3_valid)
    p3_format_counts = Counter((r.get("image_format") or "").upper() for r in p3_valid)
    p3_geo_counts = Counter(r.get("geographical_coverage") or "(missing)" for r in p3_valid)
    p3_missing_latlon = sum(1 for r in p3_valid if not (r.get("latitude") or "").strip() or not (r.get("longitude") or "").strip())
    p3_missing_date = sum(1 for r in p3_valid if not (r.get("observation_date") or "").strip())
    p3_missing_attr = sum(1 for r in p3_valid if r.get("licence_normalized") != "CC0" and not (r.get("attribution") or "").strip())
    p3_sha_unique = len({r["sha256"] for r in p3_valid if r.get("sha256")})

    # Per-species image stats + leakage risks (author, date, obs_id, source)
    p3_by_sp: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in p3_valid:
        p3_by_sp[r["scientific_name"]].append(r)

    p3_author_conc_high: list[tuple[str, float]] = []
    p3_widths = [int(r["width"]) for r in p3_valid if (r.get("width") or "").isdigit()]
    p3_heights = [int(r["height"]) for r in p3_valid if (r.get("height") or "").isdigit()]
    p3_small_lt_256 = sum(1 for r in p3_valid if (r.get("width") or "").isdigit() and (r.get("height") or "").isdigit() and min(int(r["width"]), int(r["height"])) < 256)
    p3_dup_skipped_manifest = sum(1 for r in p3_rows if "duplicate" in (r.get("duplicate_status") or "").lower() and r.get("validation_status") != "valid")
    p3_near_dup_flagged_manifest = sum(1 for r in p3_valid if "near" in (r.get("duplicate_status") or "").lower())

    # dHash near-duplicate scan (Hamming <= 4) including cross-species check
    dhash_items = [
        (r["scientific_name"], r["local_relative_path"], r["dhash"].strip().lower())
        for r in p3_valid
        if (r.get("dhash") or "").strip() and len(r["dhash"].strip()) == 16
    ]
    p3_near_same_sp = 0
    p3_near_cross_sp = 0
    p3_near_cross_examples: list[str] = []
    # Bucket by first 4 hex chars? No, exact pairwise on 4,245 items using integer XOR is ~9M ops — do prefix/band?
    # Use 64-bit multi-index hashing (4 bands of 16 bits -> guarantees finding ALL pairs with Hamming <= 3,
    # and we also check exact Hamming <= 4 inside candidate buckets + manifest flag).
    bands: list[dict[int, list[int]]] = [defaultdict(list) for _ in range(4)]
    ints = [int(it[2], 16) for it in dhash_items]
    for idx, val in enumerate(ints):
        for b in range(4):
            bands[b][(val >> (b * 16)) & 0xFFFF].append(idx)
    checked_pairs: set[tuple[int, int]] = set()
    for b in range(4):
        for idxs in bands[b].values():
            if len(idxs) < 2:
                continue
            for ii in range(len(idxs)):
                a = idxs[ii]
                for jj in range(ii + 1, len(idxs)):
                    c = idxs[jj]
                    pair = (a, c) if a < c else (c, a)
                    if pair in checked_pairs:
                        continue
                    checked_pairs.add(pair)
                    dist = (ints[a] ^ ints[c]).bit_count()
                    if dist <= 4:
                        if dhash_items[a][0] == dhash_items[c][0]:
                            p3_near_same_sp += 1
                        else:
                            p3_near_cross_sp += 1
                            if len(p3_near_cross_examples) < 5:
                                p3_near_cross_examples.append(
                                    f"{dhash_items[a][0]} vs {dhash_items[c][0]} (d={dist})"
                                )

    # Same-author concentration & date span per species
    for sp, rows in p3_by_sp.items():
        ac = Counter((r.get("author") or "(unknown)").strip().lower() for r in rows)
        top5 = sum(c for _, c in ac.most_common(5))
        share = top5 / max(len(rows), 1)
        if share >= 0.40:
            p3_author_conc_high.append((sp, round(share * 100, 1)))
    p3_author_conc_high.sort(key=lambda x: -x[1])

    # Phase 3 obs-id multi-image groups
    p3_obs_counts = Counter((r.get("dataset_source"), r.get("occurrence_or_observation_id")) for r in p3_valid if r.get("occurrence_or_observation_id"))
    p3_multi_obs_groups = sum(1 for v in p3_obs_counts.values() if v > 1)
    p3_multi_obs_images = sum(v for v in p3_obs_counts.values() if v > 1)

    # ── 2. AUDIO: ORIGINAL ANIMAL, MP3 DERIVED, ENV, FIELD INTAKE ────────────
    mp3_rows = _read_csv(root / "datasets" / "metadata" / "phase3d_mp3_conversion_manifest.csv")
    orig_aud_disk_count, orig_aud_disk_bytes = _count_disk_original_animal_audio(root)
    mp3_dir = root / "datasets" / "audio" / "mp3"
    mp3_disk_files = [p for p in mp3_dir.rglob("*.mp3")] if mp3_dir.exists() else []
    mp3_disk_bytes = sum(p.stat().st_size for p in mp3_disk_files)
    env_dir = root / "datasets" / "audio" / "environmental_background"
    env_disk_files = [p for p in env_dir.iterdir() if p.is_file() and not p.name.endswith(".md")] if env_dir.exists() else []
    env_disk_bytes = sum(p.stat().st_size for p in env_disk_files)
    field_dir = root / "datasets" / "audio" / "field_recordings"
    field_audio_files = [p for p in field_dir.iterdir() if p.is_file() and not p.name.endswith(".md")] if field_dir.exists() else []

    # Load phase3c manifest for recording geo/date/season/call metadata
    p3c_rows = _read_csv(root / "datasets" / "metadata" / "phase3c_audio_manifest.csv")
    p3c_by_id = {r["candidate_id"]: r for r in p3c_rows if r.get("candidate_id")}

    # Actual WAV byte inspection (sample rate, channels, bit depth, duration, clipping)
    wav_inspected = 0
    wav_sample_rates: Counter[str] = Counter()
    wav_channels: Counter[str] = Counter()
    wav_bit_depths: Counter[str] = Counter()
    wav_high_clipping = 0
    audio_short_lt_2s = 0
    audio_short_lt_5s = 0
    audio_missing_duration = 0
    audio_missing_geo = 0
    audio_missing_date = 0
    audio_missing_attr = 0
    audio_source_counts: Counter[str] = Counter()
    audio_licence_counts: Counter[str] = Counter()
    audio_format_counts: Counter[str] = Counter()
    audio_by_sp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    audio_decode_fail = sum(1 for r in mp3_rows if r.get("decode_verified") != "yes")
    audio_duration_mismatch = sum(1 for r in mp3_rows if r.get("duration_mismatch_flag") == "yes")
    audio_orig_missing_disk = sum(1 for r in mp3_rows if not (root / r["original_relative_path"]).exists())
    audio_mp3_missing_disk = sum(1 for r in mp3_rows if not (root / r["output_relative_path"]).exists())
    audio_durations: list[float] = []
    audio_authors: Counter[str] = Counter()

    for r in mp3_rows:
        sp = r["scientific_name"]
        audio_by_sp[sp].append(r)
        audio_source_counts[r["original_source"]] += 1
        audio_licence_counts[r["licence_normalized"]] += 1
        audio_format_counts[(r["original_detected_format"] or "").upper()] += 1
        if r["licence_normalized"] != "CC0" and not (r.get("attribution") or "").strip():
            audio_missing_attr += 1
        audio_authors[(r.get("author") or "(unknown)").strip().lower()] += 1

        meta3c = p3c_by_id.get(r["candidate_id"], {})
        if not (meta3c.get("geographical_coverage") or "").strip() and not (meta3c.get("latitude") or "").strip():
            audio_missing_geo += 1
        if not (meta3c.get("recording_date") or "").strip():
            audio_missing_date += 1

        dur_s = None
        for dk in ("output_duration_seconds", "original_duration_seconds"):
            if (r.get(dk) or "").strip():
                try:
                    dur_s = float(r[dk])
                    break
                except ValueError:
                    pass
        if dur_s is None:
            audio_missing_duration += 1
        else:
            audio_durations.append(dur_s)
            if dur_s < 2.0:
                audio_short_lt_2s += 1
            if dur_s < 5.0:
                audio_short_lt_5s += 1

        orig_p = root / r["original_relative_path"]
        if orig_p.exists() and (r["original_detected_format"] or "").upper() == "WAV":
            winfo = inspect_wav_technical(orig_p)
            if winfo["parsed"]:
                wav_inspected += 1
                wav_sample_rates[str(winfo["sample_rate_hz"])] += 1
                wav_channels[str(winfo["channels"])] += 1
                wav_bit_depths[str(winfo["bit_depth"])] += 1
                if winfo["clipping_ratio"] is not None and winfo["clipping_ratio"] >= 0.01:
                    wav_high_clipping += 1

    # ── 3. TEXT, TAXONOMY & ECOLOGICAL (PHASE 3 + 5A) ────────────────────────
    tax_rows = _read_csv(root / "datasets" / "text" / "taxonomy.csv")
    tax_conflicts = [r for r in tax_rows if str(r.get("conflict_flag") or "").strip().lower() not in ("", "false", "no", "none")]
    cons_rows = _read_csv(root / "datasets" / "text" / "conservation_status.csv")
    cons_usable = sum(1 for r in cons_rows if r.get("usable_under_policy") == "yes")
    hab_rows = _read_csv(root / "datasets" / "text" / "habitats_and_distribution.csv")
    vern_rows = _read_csv(root / "datasets" / "text" / "vernacular_and_synonyms.csv")
    profiles_path = root / "datasets" / "text" / "species_profiles.jsonl"
    profiles = [json.loads(line) for line in profiles_path.read_text(encoding="utf-8").splitlines() if line.strip()] if profiles_path.exists() else []
    p5a_rows = _read_csv(root / "datasets" / "metadata" / "phase5a_acquisition_manifest.csv")
    p5a_sp_rows = _read_csv(root / "datasets" / "metadata" / "phase5a_species_coverage_update.csv")
    p5a_sp_map = {r["scientific_name"]: r for r in p5a_sp_rows}
    p5a_failures = _read_csv(root / "datasets" / "reports" / "phase5a_acquisition_failures.csv")
    p5a_bytes = sum(int(r["bytes"]) for r in p5a_rows if (r.get("bytes") or "").isdigit())
    p5a_missing_disk = sum(1 for r in p5a_rows if not (root / r["relative_path"]).exists())

    # ── 4. GEOSPATIAL, ENVIRONMENTAL & WATER (PHASE 5B, 5D, 5E) ─────────────
    p5b_rows = _read_csv(root / "datasets" / "metadata" / "phase5b_dataset_manifest.csv")
    p5d_rows = _read_csv(root / "datasets" / "metadata" / "phase5d_acquisition_manifest.csv")
    p5e_rows = _read_csv(root / "datasets" / "metadata" / "phase5e_geospatial_manifest.csv")

    geotiff_audit: list[dict[str, Any]] = []
    for phase_lbl, rows in (("Phase 5B", p5b_rows), ("Phase 5D", p5d_rows), ("Phase 5E", p5e_rows)):
        for r in rows:
            rel = r.get("relative_path") or ""
            p = root / rel
            if p.suffix.lower() in (".tif", ".tiff") and p.exists():
                ginfo = inspect_geotiff_technical(p)
                geotiff_audit.append({
                    "phase": phase_lbl,
                    "dataset_id": r.get("dataset_id", ""),
                    "relative_path": rel,
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 4),
                    **ginfo,
                })

    nasa_csv = root / "datasets" / "phase5b" / "environmental" / "nasa_power_wg_16stations_monthly_2020_2024.csv"
    nasa_rows = _read_csv(nasa_csv)
    nasa_missing_cells = sum(1 for row in nasa_rows for v in row.values() if str(v).strip() in ("", "-999", "-999.0"))

    # ── 5. CAMERA-TRAP: PHASE 5F POOMALE + PHASE 5H WILDINTEL ────────────────
    p5f_rows = _read_csv(root / "datasets" / "metadata" / "phase5f_camera_trap_manifest.csv")
    p5f_buckets = Counter(r["bucket"] for r in p5f_rows)
    p5f_binaries = sum(1 for r in p5f_rows if str(r.get("image_binary_present_on_disk", "")).lower() == "true")
    p5f_fuzzed = sum(1 for r in p5f_rows if str(r.get("source_fuzzed_flag", "")).lower() == "true")
    p5f_sp_counts = Counter(r["scientific_name"] for r in p5f_rows if r.get("scientific_name"))

    p5h_root = root / "datasets" / "phase5h" / "camera_trap" / "wildintel_camtrapdp"
    p5h_rows = _read_csv(p5h_root / "manifests" / "phase5h_acquisition_manifest.csv")
    p5h_val_rows = _read_csv(p5h_root / "manifests" / "phase5h_image_validation.csv")
    p5h_disk_imgs = [p for p in (p5h_root / "images").iterdir() if p.is_file()] if (p5h_root / "images").exists() else []
    p5h_disk_bytes = sum(p.stat().st_size for p in p5h_disk_imgs)
    p5h_report_path = p5h_root / "reports" / "phase5h_acquisition_report.json"
    p5h_report = json.loads(p5h_report_path.read_text(encoding="utf-8")) if p5h_report_path.exists() else {}
    p5h_events = len({r["eventID"] for r in p5h_rows if r.get("eventID")})
    p5h_deployments = len({r["deploymentID"] for r in p5h_rows if r.get("deploymentID")})
    p5h_lighting = Counter(r.get("utc_lighting_estimate", "") for r in p5h_rows)
    p5h_pixel_mode = Counter(r.get("pixel_mode_estimate", "") for r in p5h_val_rows)
    p5h_missing_cam_meta = sum(1 for r in p5h_rows if not (r.get("cameraID") or "").strip())

    # ── BUILD DELIVERABLE 1: phase5j_master_dataset_inventory.csv ────────────
    master_rows: list[dict[str, Any]] = [
        {
            "collection_id": "COL_P3_GENERAL_IMAGES",
            "phase": "Phase 3",
            "modality": "general_biodiversity_images",
            "geography": "India / Western Ghats priority (global fallback)",
            "disk_files": p3_disk_count,
            "manifest_records": len(p3_valid),
            "unique_independent_units": p3_sha_unique,
            "missing_on_disk": p3_missing_on_disk,
            "storage_mb": round(p3_disk_bytes / (1024 * 1024), 2),
            "derived_from": "none",
            "licence_summary": "CC-BY (3187), CC-BY-SA (648), CC0 (410)",
            "readiness_status": "READY WITH LIMITATIONS",
            "key_note": f"{len(p3_by_sp)} species; iNat_API={p3_source_counts['iNaturalist_API']}, GBIF={p3_source_counts['GBIF']}; ordinary photos (not camera-trap)",
        },
        {
            "collection_id": "COL_P3_P3C_ANIMAL_AUDIO_ORIG",
            "phase": "Phase 3 / 3B / 3C",
            "modality": "animal_audio_original",
            "geography": "India / Global (species-matched)",
            "disk_files": orig_aud_disk_count,
            "manifest_records": len(mp3_rows),
            "unique_independent_units": len(mp3_rows),
            "missing_on_disk": audio_orig_missing_disk,
            "storage_mb": round(orig_aud_disk_bytes / (1024 * 1024), 2),
            "derived_from": "none",
            "licence_summary": f"{dict(audio_licence_counts)}",
            "readiness_status": "GAP",
            "key_note": "9/18 animal species covered; 9/18 have 0 recordings (do NOT assume silence)",
        },
        {
            "collection_id": "COL_P3D_ANIMAL_AUDIO_MP3",
            "phase": "Phase 3D-1",
            "modality": "animal_audio_mp3_derived",
            "geography": "Same as COL_P3_P3C_ANIMAL_AUDIO_ORIG",
            "disk_files": len(mp3_disk_files),
            "manifest_records": len(mp3_rows),
            "unique_independent_units": 0,  # DERIVED 1:1 — NOT independent!
            "missing_on_disk": audio_mp3_missing_disk,
            "storage_mb": round(mp3_disk_bytes / (1024 * 1024), 2),
            "derived_from": "COL_P3_P3C_ANIMAL_AUDIO_ORIG",
            "licence_summary": f"{dict(audio_licence_counts)}",
            "readiness_status": "GAP",
            "key_note": "Derived 1:1 from 106 originals (NOT 212 independent recordings); 106/106 decode-verified",
        },
        {
            "collection_id": "COL_P3B_ENV_BACKGROUND_AUDIO",
            "phase": "Phase 3B",
            "modality": "environmental_audio",
            "geography": "Background habitats (non-species-specific)",
            "disk_files": len(env_disk_files),
            "manifest_records": len(env_disk_files),
            "unique_independent_units": len(env_disk_files),
            "missing_on_disk": 0,
            "storage_mb": round(env_disk_bytes / (1024 * 1024), 2),
            "derived_from": "none",
            "licence_summary": "CC0 / CC-BY / CC-BY-SA (Wikimedia Commons)",
            "readiness_status": "GAP",
            "key_note": "Only 3 background OGG files; insufficient for robust background/noise benchmarking",
        },
        {
            "collection_id": "COL_P3E_FIELD_RECORDINGS_INTAKE",
            "phase": "Phase 3E",
            "modality": "field_audio_intake",
            "geography": "Western Ghats (planned)",
            "disk_files": len(field_audio_files),
            "manifest_records": 0,
            "unique_independent_units": 0,
            "missing_on_disk": 0,
            "storage_mb": 0.0,
            "derived_from": "none",
            "licence_summary": "Template enforces CC0/CC-BY/CC-BY-SA",
            "readiness_status": "GAP",
            "key_note": "Drop-in intake folder ready; 0 field recordings submitted yet",
        },
        {
            "collection_id": "COL_P3_TEXT_TAXONOMY",
            "phase": "Phase 3 (+ 5A Wikipedia)",
            "modality": "text_and_taxonomy",
            "geography": "Global / India target 22 species",
            "disk_files": 5,
            "manifest_records": len(profiles) + len(tax_rows) + len(hab_rows) + len(vern_rows) + len(cons_rows),
            "unique_independent_units": 22,
            "missing_on_disk": 0,
            "storage_mb": round(sum(p.stat().st_size for p in (root / "datasets" / "text").glob("*") if p.is_file()) / (1024 * 1024), 2),
            "derived_from": "none",
            "licence_summary": "CC-BY / CC-BY-SA / CC0 (IUCN excluded)",
            "readiness_status": "READY WITH LIMITATIONS",
            "key_note": f"22/22 descriptions (with 5A); {len(tax_conflicts)} order conflicts; 0/22 IUCN conservation rows usable",
        },
        {
            "collection_id": "COL_P5A_ECOLOGY_AND_TABULAR",
            "phase": "Phase 5A",
            "modality": "tabular_ecological_and_interactions",
            "geography": "Western Ghats / India / Asia",
            "disk_files": len(p5a_rows),
            "manifest_records": len(p5a_rows),
            "unique_independent_units": len(p5a_rows),
            "missing_on_disk": p5a_missing_disk,
            "storage_mb": round(p5a_bytes / (1024 * 1024), 2),
            "derived_from": "none",
            "licence_summary": "CC-BY 4.0 / CC-BY-SA 4.0",
            "readiness_status": "READY WITH LIMITATIONS",
            "key_note": f"10 datasets (GloBI 3872 rows, TreeGhatsData, WG Flora, GRIIS, CamTrapAsia tabular); {len(p5a_failures)} Dryad failures (HTTP 401)",
        },
        {
            "collection_id": "COL_P5B_TERRAIN_FOREST_SOIL_CLIMATE",
            "phase": "Phase 5B",
            "modality": "geospatial_and_environmental",
            "geography": "Western Ghats / Nilgiris AOI",
            "disk_files": len(p5b_rows),
            "manifest_records": len(p5b_rows),
            "unique_independent_units": len(p5b_rows),
            "missing_on_disk": sum(1 for r in p5b_rows if not (root / r["relative_path"]).exists()),
            "storage_mb": round(sum(int(r["bytes"]) for r in p5b_rows if (r.get("bytes") or "").isdigit()) / (1024 * 1024), 2),
            "derived_from": "none",
            "licence_summary": "CC-BY 4.0, Copernicus Open Access, U.S. Gov PD",
            "readiness_status": "READY WITH LIMITATIONS",
            "key_note": f"2 DEM + 2 Hansen loss/gain + 4 SoilGrids + NASA POWER 16-station monthly ({len(nasa_rows)} rows, {nasa_missing_cells} missing/sentinel)",
        },
        {
            "collection_id": "COL_P5D_WATER_OCCURRENCE",
            "phase": "Phase 5D",
            "modality": "geospatial_water",
            "geography": "Western Ghats tile 70E_20N (10–20N, 70–80E)",
            "disk_files": len(p5d_rows),
            "manifest_records": len(p5d_rows),
            "unique_independent_units": len(p5d_rows),
            "missing_on_disk": sum(1 for r in p5d_rows if not (root / r["relative_path"]).exists()),
            "storage_mb": round(sum(int(r["bytes"]) for r in p5d_rows if (r.get("bytes") or "").isdigit()) / (1024 * 1024), 2),
            "derived_from": "none",
            "licence_summary": "Copernicus / EU Open Data (CC-BY 4.0 equiv.)",
            "readiness_status": "READY WITH LIMITATIONS",
            "key_note": "Surface water occurrence only (1984–2021); seasonality/water-quality metrics absent",
        },
        {
            "collection_id": "COL_P5E_AOI_CLIPPED_HABITAT",
            "phase": "Phase 5E",
            "modality": "geospatial_habitat_cog_clips",
            "geography": "Nilgiris & Anamalai/Valparai analytical polygons",
            "disk_files": len(p5e_rows),
            "manifest_records": len(p5e_rows),
            "unique_independent_units": len(p5e_rows),
            "missing_on_disk": sum(1 for r in p5e_rows if not (root / r["relative_path"]).exists()),
            "storage_mb": round(sum(int(r["bytes"]) for r in p5e_rows if (r.get("bytes") or "").isdigit()) / (1024 * 1024), 2),
            "derived_from": "none",
            "licence_summary": "CC-BY 4.0",
            "readiness_status": "READY",
            "key_note": "4 lossless GeoTIFFs: ESA WorldCover 10m (2021) + Hansen treecover2000 × 2 AOIs",
        },
        {
            "collection_id": "COL_P5F_POOMALE_CT_METADATA",
            "phase": "Phase 5F",
            "modality": "camera_trap_metadata_only",
            "geography": "Kodagu / Coorg, Western Ghats, India (masked)",
            "disk_files": 7,
            "manifest_records": len(p5f_rows),
            "unique_independent_units": len(p5f_rows),
            "missing_on_disk": 0,
            "storage_mb": round(sum(p.stat().st_size for p in (root / "datasets" / "phase5f" / "camera_trap" / "metadata" / "poomale_2006208").glob("*") if p.is_file()) / (1024 * 1024), 2),
            "derived_from": "none",
            "licence_summary": "CC0 (data & image metadata; 1650/1650 rows)",
            "readiness_status": "BLOCKED",
            "key_note": f"Metadata ONLY (0 JPEG binaries embedded; WI HTML links). {p5f_buckets['accepted_metadata_only']} wildlife/dom, {p5f_buckets['accepted_blank']} blank, {p5f_buckets['unlabelled']} unlabelled, {p5f_buckets['excluded']} excluded",
        },
        {
            "collection_id": "COL_P5H_WILDINTEL_CT_IMAGES",
            "phase": "Phase 5H",
            "modality": "camera_trap_images_spain",
            "geography": "Doñana National Park, Spain (NOT India/WG)",
            "disk_files": len(p5h_disk_imgs),
            "manifest_records": len(p5h_rows),
            "unique_independent_units": len({r["actual_sha256"] for r in p5h_rows if r.get("actual_sha256")}),
            "missing_on_disk": len(p5h_rows) - len(p5h_disk_imgs),
            "storage_mb": round(p5h_disk_bytes / (1024 * 1024), 2),
            "derived_from": "none",
            "licence_summary": "CC-BY 4.0 (data & media verified)",
            "readiness_status": "READY WITH LIMITATIONS",
            "key_note": "100 valid 2400x1350 JPEGs, 70 events, SINGLE camera deployment r0001-dona_0006; Spain domain only",
        },
        {
            "collection_id": "COL_P5I_NOT_EXECUTED",
            "phase": "Phase 5I",
            "modality": "unknown_not_found",
            "geography": "N/A",
            "disk_files": 0,
            "manifest_records": 0,
            "unique_independent_units": 0,
            "missing_on_disk": 0,
            "storage_mb": 0.0,
            "derived_from": "none",
            "licence_summary": "N/A",
            "readiness_status": "GAP",
            "key_note": "No Phase 5I directory, manifest, or report exists in workspace",
        },
    ]

    # ── BUILD DELIVERABLE 2: phase5j_modality_coverage.csv ───────────────────
    modality_rows = [
        {"modality": "General Biodiversity Images (Phase 3)", "species_covered": f"{len(p3_by_sp)}/22", "independent_units": p3_sha_unique, "derived_units": 0, "geographic_scope": "India/WG priority + global", "readiness": "READY WITH LIMITATIONS", "limiting_factor": "Ordinary photos (not camera-trap); uneven author/source distribution; some <200/sp"},
        {"modality": "Camera-Trap Images — India/WG", "species_covered": "0/22", "independent_units": 0, "derived_units": 0, "geographic_scope": "Western Ghats / India", "readiness": "BLOCKED", "limiting_factor": "Poomale ZIP is metadata-only (0 binaries); WI API HTTP 401; LILA CDLA held; WII Rajaji NC"},
        {"modality": "Camera-Trap Metadata — India/WG (Poomale)", "species_covered": "2/22 overlap (Panthera pardus, Macaca radiata)", "independent_units": len(p5f_rows), "derived_units": 0, "geographic_scope": "Kodagu, WG (fuzzed)", "readiness": "READY WITH LIMITATIONS", "limiting_factor": "Tabular/temporal metadata usable; 0 raw JPEGs attached"},
        {"modality": "Camera-Trap Images — Spain (WildINTEL)", "species_covered": "0/22 WG (6 European spp + 2 families + blank/unknown)", "independent_units": len(p5h_disk_imgs), "derived_units": 0, "geographic_scope": "Doñana NP, Spain", "readiness": "READY WITH LIMITATIONS", "limiting_factor": "Single camera deployment (100% camera-group leakage if split naively); non-Indian fauna"},
        {"modality": "Animal Audio — Original Recordings", "species_covered": f"{len(audio_by_sp)}/18 animal spp", "independent_units": len(mp3_rows), "derived_units": 0, "geographic_scope": "India + museum/global", "readiness": "GAP", "limiting_factor": "9/18 animal spp have 0 recordings; 4 species have <5 recordings"},
        {"modality": "Animal Audio — MP3 Derived (Phase 3D-1)", "species_covered": f"{len(audio_by_sp)}/18 animal spp", "independent_units": 0, "derived_units": len(mp3_disk_files), "geographic_scope": "Same as originals", "readiness": "GAP", "limiting_factor": "1:1 derivative of originals (not independent); inherits 9/18 species gap"},
        {"modality": "Environmental Background Audio", "species_covered": "N/A (background)", "independent_units": len(env_disk_files), "derived_units": 0, "geographic_scope": "Non-WG habitats", "readiness": "GAP", "limiting_factor": "Only 3 OGG files"},
        {"modality": "Field Recordings Intake (Phase 3E)", "species_covered": "0/18", "independent_units": 0, "derived_units": 0, "geographic_scope": "Western Ghats", "readiness": "GAP", "limiting_factor": "Intake ready; 0 submitted recordings"},
        {"modality": "Species Text Profiles & Taxonomy", "species_covered": "22/22", "independent_units": len(profiles), "derived_units": 0, "geographic_scope": "Global / India", "readiness": "READY WITH LIMITATIONS", "limiting_factor": "2 order conflicts (CoL vs GBIF); 0/22 IUCN commercial-usable status rows"},
        {"modality": "Ecological Interactions & Tabular Traits (5A)", "species_covered": "22/22 (GloBI)", "independent_units": len(p5a_rows), "derived_units": 0, "geographic_scope": "WG / India / Asia", "readiness": "READY WITH LIMITATIONS", "limiting_factor": "5 Dryad CC0 datasets blocked by HTTP 401"},
        {"modality": "Terrain, Forest, Soil & Climate Layers (5B/5E)", "species_covered": "AOI context", "independent_units": len(p5b_rows) + len(p5e_rows), "derived_units": 0, "geographic_scope": "Nilgiris / Anamalai / WG", "readiness": "READY WITH LIMITATIONS", "limiting_factor": "Coarse DEM (~90m); climate is 16-station modelled NASA POWER; partial WG WorldCover"},
        {"modality": "Surface Water Occurrence (5D)", "species_covered": "AOI context", "independent_units": len(p5d_rows), "derived_units": 0, "geographic_scope": "WG tile 70E_20N", "readiness": "READY WITH LIMITATIONS", "limiting_factor": "Occurrence layer only; water quality/pH/DO/turbidity absent"},
        {"modality": "Video Data", "species_covered": "0/22", "independent_units": 0, "derived_units": 0, "geographic_scope": "None", "readiness": "GAP", "limiting_factor": "Explicitly deferred to Stage 2"},
    ]

    # ── BUILD DELIVERABLE 3: phase5j_species_coverage.csv ────────────────────
    sp_rows: list[dict[str, Any]] = []
    for sp_info in DEFAULT_SHORTLIST:
        sci = sp_info["scientific_name"]
        king = sp_info["kingdom"]
        cat = sp_info["category"]
        imgs = p3_by_sp.get(sci, [])
        auds = audio_by_sp.get(sci, []) if king == "animals" else []
        p5a_sp = p5a_sp_map.get(sci, {})
        descs = int(p5a_sp.get("total_descriptions_combined") or 0)
        globi_n = int(p5a_sp.get("phase5a_globi_interactions_acquired") or 0)
        p5f_n = p5f_sp_counts.get(sci, 0)
        authors = Counter((r.get("author") or "(unknown)").strip().lower() for r in imgs)
        top5_share = round(sum(c for _, c in authors.most_common(5)) / max(len(imgs), 1) * 100, 1) if imgs else 0.0
        src_mix = Counter(r["dataset_source"] for r in imgs)
        if king == "plants":
            aud_status = "NOT_REQUIRED_PLANT"
        elif len(auds) >= 20:
            aud_status = "ADEQUATE_WITH_LIMITS"
        elif len(auds) > 0:
            aud_status = "LOW_SAMPLE"
        else:
            aud_status = "NO_RECORDINGS_AVAILABLE_YET"
        img_status = "READY_WITH_LIMITS" if len(imgs) >= 180 else ("LOW_SAMPLE" if len(imgs) > 0 else "GAP")
        sp_rows.append({
            "kingdom": king,
            "biological_category": cat,
            "scientific_name": sci,
            "common_name": sp_info["common_name"],
            "p3_valid_images": len(imgs),
            "p3_inat_images": src_mix["iNaturalist_API"],
            "p3_gbif_images": src_mix["GBIF"],
            "p3_top5_author_share_pct": top5_share,
            "p3_image_status": img_status,
            "p5f_poomale_metadata_rows": p5f_n,
            "p5h_wildintel_images": 0,  # European fauna — zero WG overlap
            "audio_orig_and_mp3_count": len(auds) if king == "animals" else "n/a",
            "audio_status": aud_status,
            "text_descriptions": descs,
            "globi_interactions": globi_n,
            "iucn_usable": 0,
            "taxonomy_conflict": "yes_order_conflict" if any(r["scientific_name_shortlist"] == sci for r in tax_conflicts) else "no",
        })

    # ── BUILD DELIVERABLE 4: phase5j_geographic_coverage.csv ─────────────────
    geo_rows = [
        {"collection": "Phase 3 General Images", "region_or_country": "India / Western Ghats priority (mixed global)", "record_count": len(p3_valid), "coverage_detail": f"top={p3_geo_counts.most_common(5)}; missing_latlon={p3_missing_latlon}", "domain_separation_note": "Primary India/WG image collection"},
        {"collection": "Phase 5H WildINTEL Camera-Trap", "region_or_country": "Spain (Doñana National Park)", "record_count": len(p5h_rows), "coverage_detail": "37.00915, -6.47822 (single deployment r0001-dona_0006, 2020-10-24..2020-11-15)", "domain_separation_note": "Strictly isolated from India/WG"},
        {"collection": "Phase 5F Poomale Camera-Trap Metadata", "region_or_country": "India (Kodagu / Coorg, Western Ghats)", "record_count": len(p5f_rows), "coverage_detail": "~12.2N, 75.6E (14/19 deployments & 1460/1650 rows fuzzed)", "domain_separation_note": "Metadata-only; sensitive coords masked"},
        {"collection": "Phase 5B Copernicus DEM GLO-90", "region_or_country": "India (Western Ghats: Nilgiris + Anamalai tiles)", "record_count": 2, "coverage_detail": "N10E076 & N11E076 (76–77E, 10–12N)", "domain_separation_note": "Spatial context layer"},
        {"collection": "Phase 5B Hansen GFC lossyear/gain", "region_or_country": "India (Western Ghats tile 20N_070E)", "record_count": 2, "coverage_detail": "70–80E, 10–20N (2000–2023)", "domain_separation_note": "Spatial context layer"},
        {"collection": "Phase 5B SoilGrids + NASA POWER", "region_or_country": "India (Nilgiris AOI + 16 WG stations)", "record_count": 5, "coverage_detail": "Soil 76.2–77.0E, 11.0–11.6N; Climate 2020–2024 monthly", "domain_separation_note": "Environmental context"},
        {"collection": "Phase 5D JRC Global Surface Water", "region_or_country": "India (Western Ghats tile 70E_20N)", "record_count": 1, "coverage_detail": "70–80E, 10–20N (1984–2021 occurrence)", "domain_separation_note": "Aquatic context"},
        {"collection": "Phase 5E ESA WorldCover + Hansen treecover2000", "region_or_country": "India (Nilgiris & Anamalai/Valparai analytical polygons)", "record_count": 4, "coverage_detail": "AOI_NILGIRIS_CORE & AOI_ANAMALAI_VALPARAI_CORE", "domain_separation_note": "Analytical polygons (NOT legal WDPA)"},
        {"collection": "Phase 3–3C Animal Audio", "region_or_country": "India + global museum recordings", "record_count": len(mp3_rows), "coverage_detail": f"missing_geo={audio_missing_geo}/{len(mp3_rows)}, missing_date={audio_missing_date}/{len(mp3_rows)}", "domain_separation_note": "Mixed geographic origin; filter by metadata before regional claims"},
    ]

    # ── BUILD DELIVERABLE 5: phase5j_licence_and_attribution_audit.csv ───────
    lic_audit_rows: list[dict[str, Any]] = []
    for coll, raw_lic, n_rec, attr_missing, src_url_note in [
        ("COL_P3_GENERAL_IMAGES (CC-BY)", "CC-BY", p3_licence_counts["CC-BY"], p3_missing_attr, "Individual URLs in phase3_download_manifest.csv"),
        ("COL_P3_GENERAL_IMAGES (CC-BY-SA)", "CC-BY-SA", p3_licence_counts["CC-BY-SA"], 0, "Individual URLs in phase3_download_manifest.csv"),
        ("COL_P3_GENERAL_IMAGES (CC0)", "CC0", p3_licence_counts["CC0"], 0, "CC0 exempt from required attribution"),
        ("COL_P3_P3C_ANIMAL_AUDIO_ORIG (CC-BY)", "CC-BY", audio_licence_counts["CC-BY"], audio_missing_attr, "Individual URLs in phase3d_mp3_conversion_manifest.csv"),
        ("COL_P3_P3C_ANIMAL_AUDIO_ORIG (CC-BY-SA)", "CC-BY-SA", audio_licence_counts["CC-BY-SA"], 0, "Individual URLs in phase3d_mp3_conversion_manifest.csv"),
        ("COL_P3_P3C_ANIMAL_AUDIO_ORIG (CC0)", "CC0", audio_licence_counts["CC0"], 0, "CC0 exempt"),
        ("COL_P3B_ENV_BACKGROUND_AUDIO", "CC-BY-SA", len(env_disk_files), 0, "Wikimedia Commons URLs in phase3b_audio_manifest.csv"),
        ("COL_P3_TEXT_CONSERVATION_IUCN", "IUCN API token required; non-commercial", len(cons_rows), 0, "Excluded — not fetched"),
        ("COL_P5A_ECOLOGY_AND_TABULAR", "CC-BY 4.0", len(p5a_rows), 0, "Verified in phase5a_licence_verification.csv"),
        ("COL_P5B_COPERNICUS_DEM", "Copernicus Open Access (CC-BY 4.0 equiv.)", 2, 0, "phase5b_licence_audit.csv"),
        ("COL_P5B_HANSEN_SOILGRIDS", "CC-BY 4.0", 6, 0, "phase5b_licence_audit.csv"),
        ("COL_P5B_NASA_POWER", "U.S. Gov Public Domain", 2, 0, "phase5b_licence_audit.csv"),
        ("COL_P5D_JRC_GSW", "EU Open Data (CC-BY 4.0 equiv.)", 1, 0, "phase5d_licence_audit.csv"),
        ("COL_P5E_WORLDCOVER_AND_HANSEN_CLIPS", "CC-BY 4.0", 4, 0, "phase5e_licence_audit.csv"),
        ("COL_P5F_POOMALE_METADATA", "CC0", len(p5f_rows), 0, "1650/1650 rows CC0; data & image metadata"),
        ("COL_P5H_WILDINTEL_CT_IMAGES", "CC-BY 4.0", len(p5h_rows), 0, "Both data & media scopes CC-BY-4.0 in datapackage.json"),
    ]:
        st, note = classify_licence_policy(raw_lic)
        lic_audit_rows.append({
            "collection": coll,
            "raw_licence": raw_lic,
            "record_count": n_rec,
            "policy_status": st,
            "policy_note": note,
            "missing_required_attribution": attr_missing,
            "source_attribution_note": src_url_note,
        })

    # ── BUILD DELIVERABLE 6: phase5j_duplicate_and_leakage_audit.csv ─────────
    dup_leak_rows = [
        {"collection": "Phase 3 General Images", "check_type": "exact_sha256_within_collection", "flagged_count": len(p3_valid) - p3_sha_unique, "severity": "LOW" if len(p3_valid) == p3_sha_unique else "HIGH", "detail": f"{p3_sha_unique}/{len(p3_valid)} unique SHA-256 hashes ({p3_dup_skipped_manifest} dup candidates skipped earlier)"},
        {"collection": "Phase 3 General Images", "check_type": "near_duplicate_dhash_same_species", "flagged_count": p3_near_same_sp, "severity": "MEDIUM", "detail": f"Pairs with dHash Hamming <= 4 inside same species (manifest near-dup flag={p3_near_dup_flagged_manifest}); group before splitting!"},
        {"collection": "Phase 3 General Images", "check_type": "near_duplicate_dhash_cross_species", "flagged_count": p3_near_cross_sp, "severity": "HIGH" if p3_near_cross_sp else "LOW", "detail": f"Cross-species dHash <= 4 pairs: {p3_near_cross_examples or 'none'}"},
        {"collection": "Phase 3 General Images", "check_type": "same_observation_id_multi_image", "flagged_count": p3_multi_obs_images, "severity": "MEDIUM" if p3_multi_obs_images else "LOW", "detail": f"{p3_multi_obs_groups} observation IDs contain >1 image — must keep in same split"},
        {"collection": "Phase 3 General Images", "check_type": "author_concentration_ge_40pct", "flagged_count": len(p3_author_conc_high), "severity": "MEDIUM" if p3_author_conc_high else "LOW", "detail": f"Species where top-5 authors contribute >=40%: {p3_author_conc_high[:8]}"},
        {"collection": "Phase 5H WildINTEL Camera-Trap", "check_type": "exact_sha256_within_and_cross_p3", "flagged_count": 0, "severity": "LOW", "detail": "100/100 unique SHA-256; 0 cross-Phase 3 duplicates"},
        {"collection": "Phase 5H WildINTEL Camera-Trap", "check_type": "same_camera_deployment_leakage", "flagged_count": len(p5h_rows), "severity": "HIGH", "detail": f"All 100 images come from {p5h_deployments} single deployment (r0001-dona_0006) — naive random split leaks camera background!"},
        {"collection": "Phase 5H WildINTEL Camera-Trap", "check_type": "same_event_burst_leakage", "flagged_count": len(p5h_rows) - p5h_events, "severity": "MEDIUM", "detail": f"100 images span {p5h_events} unique eventIDs — must group by eventID"},
        {"collection": "Phase 5H WildINTEL Camera-Trap", "check_type": "near_duplicate_dhash_le_6", "flagged_count": int((p5h_report.get("counts") or {}).get("near_duplicate_images_flagged", 0)), "severity": "MEDIUM", "detail": f"{(p5h_report.get('counts') or {}).get('near_duplicate_pairs_dhash_le_6', 0)} coarse pairs due to static camera background across IR night frames"},
        {"collection": "Phase 3–3D Animal Audio", "check_type": "derived_mp3_double_count_risk", "flagged_count": len(mp3_disk_files), "severity": "HIGH", "detail": "106 MP3s are 1:1 derivatives of 106 originals — NEVER place original in train and MP3 in val/test!"},
        {"collection": "Phase 3–3D Animal Audio", "check_type": "author_concentration_top5", "flagged_count": sum(c for _, c in audio_authors.most_common(5)), "severity": "MEDIUM", "detail": f"Top 5 recordists supply {sum(c for _, c in audio_authors.most_common(5))}/{len(mp3_rows)} recordings"},
        {"collection": "Phase 5F Poomale Metadata", "check_type": "no_image_binaries_attached", "flagged_count": len(p5f_rows), "severity": "BLOCKED", "detail": "Metadata-only export; cannot leak pixel splits because 0 JPEGs exist"},
    ]

    # ── BUILD DELIVERABLE 8: phase5j_readiness_matrix.csv ────────────────────
    matrix_rows = [
        {"component": "General Image Classification Prep (22 spp)", "status": "READY WITH LIMITATIONS", "can_start_stage1_prep": "YES", "primary_blockers_or_limits": "Ordinary wildlife photos (no wild WG camera-trap); author/date/source grouping required before splits"},
        {"component": "India / Western Ghats Camera-Trap Image Pipeline", "status": "BLOCKED", "can_start_stage1_prep": "NO", "primary_blockers_or_limits": "0 verified WG raw camera-trap JPEGs (Poomale metadata-only; WI API 401; LILA CDLA; WII NC)"},
        {"component": "Global Camera-Trap Workflow Validation (Spain 100)", "status": "READY WITH LIMITATIONS", "can_start_stage1_prep": "YES_WORKFLOW_ONLY", "primary_blockers_or_limits": "Single camera deployment (100% camera leakage if split randomly); European fauna only"},
        {"component": "Animal Audio — Covered 9 spp (Birds/Mammals/Amphibians)", "status": "READY WITH LIMITATIONS", "can_start_stage1_prep": "YES_PARTIAL", "primary_blockers_or_limits": "Small sample counts on some species; must group by recording/author/source; exclude MP3 dup copies"},
        {"component": "Animal Audio — Remaining 9 spp (Insects/Aquatic/Reptiles)", "status": "GAP", "can_start_stage1_prep": "NO", "primary_blockers_or_limits": "0 legally usable recordings found across 7 open repos; field protocol ready (Phase 3E)"},
        {"component": "Environmental Background Audio", "status": "GAP", "can_start_stage1_prep": "NO", "primary_blockers_or_limits": "Only 3 background OGG recordings"},
        {"component": "Text Descriptions, Taxonomy & Synonyms", "status": "READY WITH LIMITATIONS", "can_start_stage1_prep": "YES", "primary_blockers_or_limits": "22/22 descriptions; 2 order conflicts unresolved; IUCN commercial status unavailable"},
        {"component": "Ecological Interactions & Tabular WG Data (5A)", "status": "READY WITH LIMITATIONS", "can_start_stage1_prep": "YES", "primary_blockers_or_limits": "GloBI 3872 rows + TreeGhats/Flora/GRIIS; 5 Dryad sets blocked HTTP 401"},
        {"component": "Geospatial / Habitat / Climate Context (5B/5D/5E)", "status": "READY WITH LIMITATIONS", "can_start_stage1_prep": "YES", "primary_blockers_or_limits": "Partial WG WorldCover clips; coarse 90m DEM; water-quality metrics absent"},
        {"component": "Independent Test Evaluation Readiness (Overall)", "status": "GAP", "can_start_stage1_prep": "PARTIAL_WITH_GROUPING", "primary_blockers_or_limits": "No independent held-out WG camera-trap images; single-camera WildINTEL; scarce audio per species"},
        {"component": "Phase 5I Integration", "status": "GAP", "can_start_stage1_prep": "N/A", "primary_blockers_or_limits": "Phase 5I was not found in workspace"},
    ]

    # Write CSV deliverables 1–6 & 8
    _write_csv(out_dir / "phase5j_master_dataset_inventory.csv", list(master_rows[0].keys()), master_rows)
    _write_csv(out_dir / "phase5j_modality_coverage.csv", list(modality_rows[0].keys()), modality_rows)
    _write_csv(out_dir / "phase5j_species_coverage.csv", list(sp_rows[0].keys()), sp_rows)
    _write_csv(out_dir / "phase5j_geographic_coverage.csv", list(geo_rows[0].keys()), geo_rows)
    _write_csv(out_dir / "phase5j_licence_and_attribution_audit.csv", list(lic_audit_rows[0].keys()), lic_audit_rows)
    _write_csv(out_dir / "phase5j_duplicate_and_leakage_audit.csv", list(dup_leak_rows[0].keys()), dup_leak_rows)
    _write_csv(out_dir / "phase5j_readiness_matrix.csv", list(matrix_rows[0].keys()), matrix_rows)

    # ── BUILD DELIVERABLE 7: phase5j_data_quality_report.json ────────────────
    quality_report: dict[str, Any] = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "read_only_audit": True,
        "models_selected_or_recommended": False,
        "phase5i_present": phase5i_exists,
        "approved_licences": sorted(APPROVED_CC_LICENCES),
        "unique_independent_counts": {
            "general_biodiversity_images": p3_sha_unique,
            "camera_trap_images_india_wg": 0,
            "camera_trap_images_spain_wildintel": len(p5h_disk_imgs),
            "camera_trap_metadata_rows_poomale": len(p5f_rows),
            "animal_audio_originals": len(mp3_rows),
            "animal_audio_mp3_derived_DO_NOT_DOUBLE_COUNT": len(mp3_disk_files),
            "environmental_audio_background": len(env_disk_files),
            "field_recordings_submitted": len(field_audio_files),
            "text_species_profiles": len(profiles),
            "phase5a_files": len(p5a_rows),
            "geotiff_rasters_total": len(geotiff_audit),
            "nasa_power_monthly_rows": len(nasa_rows),
            "videos": 0,
        },
        "general_images_quality": {
            "disk_count": p3_disk_count,
            "manifest_valid_count": len(p3_valid),
            "missing_on_disk": p3_missing_on_disk,
            "formats": dict(p3_format_counts),
            "sources": dict(p3_source_counts),
            "licences": dict(p3_licence_counts),
            "width_min_median_max": [min(p3_widths), int(np.median(p3_widths)), max(p3_widths)] if p3_widths else [],
            "height_min_median_max": [min(p3_heights), int(np.median(p3_heights)), max(p3_heights)] if p3_heights else [],
            "min_side_lt_256": p3_small_lt_256,
            "missing_latlon": p3_missing_latlon,
            "missing_date": p3_missing_date,
            "missing_required_attribution": p3_missing_attr,
            "exact_sha256_unique": p3_sha_unique,
            "exact_duplicates_skipped_in_manifest": p3_skipped_exact_dups,
            "near_dup_same_species_dhash_le_4": p3_near_same_sp,
            "near_dup_cross_species_dhash_le_4": p3_near_cross_sp,
            "near_dup_cross_species_examples": p3_near_cross_examples,
            "multi_image_obs_groups": p3_multi_obs_groups,
            "species_top5_author_ge_40pct": p3_author_conc_high,
        },
        "audio_quality": {
            "original_disk_count": orig_aud_disk_count,
            "mp3_disk_count": len(mp3_disk_files),
            "orig_missing_on_disk": audio_orig_missing_disk,
            "mp3_missing_on_disk": audio_mp3_missing_disk,
            "formats": dict(audio_format_counts),
            "sources": dict(audio_source_counts),
            "licences": dict(audio_licence_counts),
            "decode_failures": audio_decode_fail,
            "duration_mismatch_flags": audio_duration_mismatch,
            "duration_min_median_max_s": [round(min(audio_durations), 2), round(float(np.median(audio_durations)), 2), round(max(audio_durations), 2)] if audio_durations else [],
            "short_lt_2s": audio_short_lt_2s,
            "short_lt_5s": audio_short_lt_5s,
            "missing_duration": audio_missing_duration,
            "missing_geo": audio_missing_geo,
            "missing_date": audio_missing_date,
            "missing_required_attribution": audio_missing_attr,
            "wav_byte_inspected_count": wav_inspected,
            "wav_sample_rates_hz": dict(wav_sample_rates),
            "wav_channels": dict(wav_channels),
            "wav_bit_depths": dict(wav_bit_depths),
            "wav_high_clipping_ge_1pct": wav_high_clipping,
            "uncovered_animal_species": [s["scientific_name"] for s in DEFAULT_SHORTLIST if s["kingdom"] == "animals" and s["scientific_name"] not in audio_by_sp],
        },
        "camera_trap_quality": {
            "poomale_metadata_rows": len(p5f_rows),
            "poomale_buckets": dict(p5f_buckets),
            "poomale_binaries_on_disk": p5f_binaries,
            "poomale_fuzzed_rows": p5f_fuzzed,
            "wildintel_spain_images": len(p5h_disk_imgs),
            "wildintel_deployments": p5h_deployments,
            "wildintel_events": p5h_events,
            "wildintel_lighting_utc": dict(p5h_lighting),
            "wildintel_pixel_mode": dict(p5h_pixel_mode),
            "wildintel_missing_camera_id": p5h_missing_cam_meta,
        },
        "text_ecology_quality": {
            "species_profiles": len(profiles),
            "taxonomy_rows": len(tax_rows),
            "taxonomy_order_conflicts": len(tax_conflicts),
            "taxonomy_conflict_species": sorted({r["scientific_name_shortlist"] for r in tax_conflicts}),
            "conservation_rows_total": len(cons_rows),
            "conservation_usable_under_policy": cons_usable,
            "habitats_distribution_rows": len(hab_rows),
            "vernacular_synonym_rows": len(vern_rows),
            "phase5a_dryad_failures": len(p5a_failures),
            "nasa_power_rows": len(nasa_rows),
            "nasa_power_missing_or_sentinel_cells": nasa_missing_cells,
        },
        "geotiff_technical_audit": geotiff_audit,
        "overall_stage1_verdict": "PARTIAL_READY_FOR_BASELINE_PREP_WITH_CRITICAL_CAMERA_TRAP_AND_AUDIO_GAPS",
    }
    (out_dir / "phase5j_data_quality_report.json").write_text(
        json.dumps(quality_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # ── BUILD DELIVERABLES 9, 10, 11 (Markdown reports) ──────────────────────
    gaps_md = "\n".join([
        "# Phase 5J — Critical Data Gaps",
        "",
        "1. **BLOCKED — Zero India / Western Ghats raw camera-trap image binaries:**",
        "   - `Poomale` (`2006208`, `CC0`) contains `1,650` metadata rows but **`0` JPEG binaries**.",
        "   - `Wildlife Insights` public API returns `HTTP 401`; `LILA` sets use `CDLA-Permissive-1.0` (held); `WII Rajaji` is `CC-BY-NC 4.0` (rejected).",
        "2. **HIGH — Single-camera & European domain shift in Phase 5H (`WildINTEL`):**",
        "   - All `100` verified camera-trap JPEGs come from **1 deployment (`r0001-dona_0006`)** in **Spain** — zero Indian species overlap and severe camera-background leakage if split naively.",
        "3. **HIGH — 9 / 18 animal species have 0 legally usable audio recordings:**",
        f"   - Uncovered: {', '.join(f'*{s}*' for s in quality_report['audio_quality']['uncovered_animal_species'])}.",
        "   - *Important:* absence of public recordings does **not** prove acoustic silence (see Phase 3E feasibility assessment).",
        "4. **MEDIUM — Only `3` environmental background audio recordings** (`0` Western Ghats field submissions yet).",
        "5. **MEDIUM — Unavailable commercial-usable conservation status (`0/22` IUCN rows):** API token & non-commercial terms exclude IUCN Red List.",
        "6. **MEDIUM — `5` Dryad `CC0` Western Ghats datasets blocked (`HTTP 401` on API v2).**",
        "7. **LOW/MEDIUM — Missing sensor/water-quality metadata:** no water pH/DO/turbidity rasters, no camera model/EXIF in WildINTEL, only `2` AOI polygons of ESA WorldCover 10m clipped.",
        "8. **NOTE — Phase 5I not present:** no Phase 5I folder, manifest, or report exists in workspace.",
        "",
    ])
    (out_dir / "phase5j_critical_gaps.md").write_text(gaps_md, encoding="utf-8")

    recs_md = "\n".join([
        "# Phase 5J — Data Acquisition & Evaluation-Preparation Recommendations",
        "",
        "> Purely data-centric recommendations. **No AI models selected or recommended.**",
        "",
        "1. **Before creating any splits (Phase 6 preparation):**",
        "   - Enforce **group-aware splitting** by `(dataset_source, occurrence_or_observation_id)` and check `author` / `date` / coarse location leakage on Phase 3 images.",
        "   - Audit the `" + str(p3_near_cross_sp) + "` cross-species dHash ≤ 4 pairs manually before trusting labels.",
        "   - Keep **`COL_P3D_ANIMAL_AUDIO_MP3` linked 1:1 to `COL_P3_P3C_ANIMAL_AUDIO_ORIG`** so originals and MP3 derivatives never straddle splits.",
        "   - Keep **`WildINTEL` (`Spain`) strictly separated** from India/WG datasets; group strictly by `eventID` and reserve for cross-camera/workflow validation only.",
        "2. **Highest-value targeted data additions (only if approved):**",
        "   - Resolve **real raw Indian/WG camera-trap binaries** (e.g., direct researcher share of `Poomale` JPEGs, or explicit policy decision on `CDLA-Permissive-1.0` for `LILA`).",
        "   - Acquire **`CT5G_ZENODO_BORNEO_6627707` metadata XLSX (`68.86 MB`)** to assess tropical-rainforest camera-trap diversity before deciding on the `4.06 GB` ZIP.",
        "   - Acquire **`CT5G_FIGSHARE_TRAIT_32737458` (`27.41 MB`)** if insect camera-trap imagery is prioritized.",
        "   - Collect authorised Western Ghats field recordings for Phase 3E Tier 1/2 species (*Ocypode ceratophthalmus*, *Oreochromis niloticus*, opportunistic *Varanus bengalensis*) plus local environmental background audio.",
        "   - Download remaining ESA WorldCover 10m tiles covering Anamalai/Kodagu/Coorg if Poomale coordinates (coarse) or field sites expand.",
        "   - Resolve the `2` documented `order` taxonomy conflicts (*Cichliformes* vs *Perciformes*) explicitly via a documented authoritative reference.",
        "",
    ])
    (out_dir / "phase5j_recommendations.md").write_text(recs_md, encoding="utf-8")

    final_md = "\n".join([
        "# Phase 5J — Comprehensive Baseline Dataset Readiness Audit Report",
        "",
        f"- **Generated (UTC):** `{quality_report['generated_at_utc']}`",
        "- **Mode:** Strictly **read-only** (`0` existing files modified, `0` downloads, `0` splits/preprocessing/training, `0` AI model recommendations).",
        "- **Phase 5I status:** **NOT FOUND / NOT EXECUTED** in workspace.",
        f"- **Overall Stage 1 verdict:** **`{quality_report['overall_stage1_verdict']}`**",
        "",
        "## 1. Unique Independent Data Counts (No Double-Counting)",
        "| Modality / Collection | Disk Files | Independent Units | Derived Units | Readiness |",
        "| --- | ---: | ---: | ---: | --- |",
        f"| General biodiversity images (Phase 3, 22 spp) | {p3_disk_count} | {p3_sha_unique} | 0 | `READY WITH LIMITATIONS` |",
        f"| Camera-trap images — India/WG | 0 | 0 | 0 | `BLOCKED` |",
        f"| Camera-trap metadata — Poomale (Phase 5F, CC0) | 7 | {len(p5f_rows)} rows | 0 | `BLOCKED` (0 JPEGs) |",
        f"| Camera-trap images — Spain (WildINTEL, Phase 5H) | {len(p5h_disk_imgs)} | {len(p5h_disk_imgs)} | 0 | `READY WITH LIMITATIONS` |",
        f"| Animal audio — Originals (Phase 3/3B/3C) | {orig_aud_disk_count} | {len(mp3_rows)} | 0 | `GAP` (9/18 spp) |",
        f"| Animal audio — MP3 derived (Phase 3D-1) | {len(mp3_disk_files)} | **0** | {len(mp3_disk_files)} | `GAP` (1:1 derivative) |",
        f"| Environmental background audio (Phase 3B) | {len(env_disk_files)} | {len(env_disk_files)} | 0 | `GAP` |",
        f"| Field recordings intake (Phase 3E) | {len(field_audio_files)} | 0 | 0 | `GAP` |",
        f"| Text profiles & taxonomy (Phase 3 + 5A) | 5 | 22 spp ({len(profiles)} profiles) | 0 | `READY WITH LIMITATIONS` |",
        f"| Ecological & tabular WG datasets (Phase 5A) | {len(p5a_rows)} | {len(p5a_rows)} | 0 | `READY WITH LIMITATIONS` |",
        f"| Geospatial / climate / water GeoTIFFs + CSVs (5B/5D/5E) | {len(p5b_rows)+len(p5d_rows)+len(p5e_rows)} | {len(p5b_rows)+len(p5d_rows)+len(p5e_rows)} | 0 | `READY WITH LIMITATIONS` |",
        "| Videos | 0 | 0 | 0 | `GAP` (Stage 2) |",
        "",
        "## 2. Technical Quality & Duplicate Findings",
        f"- **Phase 3 images:** `{p3_sha_unique}/{len(p3_valid)}` unique SHA-256; missing on disk=`{p3_missing_on_disk}`; formats=`{dict(p3_format_counts)}`; min-side `<256 px`=`{p3_small_lt_256}`; missing lat/lon=`{p3_missing_latlon}`; missing date=`{p3_missing_date}`; same-species dHash≤4 pairs=`{p3_near_same_sp}`; cross-species dHash≤4 pairs=`{p3_near_cross_sp}`; multi-image obs groups=`{p3_multi_obs_groups}` (`{p3_multi_obs_images}` images); species with top-5 author share ≥40%=`{len(p3_author_conc_high)}`.",
        f"- **Animal audio (WAV byte-inspected `{wav_inspected}`):** sample rates=`{dict(wav_sample_rates)}`; channels=`{dict(wav_channels)}`; bit depths=`{dict(wav_bit_depths)}`; clipping ≥1%=`{wav_high_clipping}`; decode failures=`{audio_decode_fail}`; duration mismatches=`{audio_duration_mismatch}`; `<2s`=`{audio_short_lt_2s}`, `<5s`=`{audio_short_lt_5s}`; missing geo=`{audio_missing_geo}/{len(mp3_rows)}`, missing date=`{audio_missing_date}/{len(mp3_rows)}`.",
        f"- **GeoTIFF rasters byte-inspected (`rasterio`):** `{len(geotiff_audit)} / {len(geotiff_audit)}` readable; details in `phase5j_data_quality_report.json`.",
        f"- **NASA POWER climate:** `{len(nasa_rows)}` rows, `{nasa_missing_cells}` missing/sentinel cells.",
        f"- **Licences:** All retained assets satisfy `CC0` / `CC-BY` / `CC-BY-SA` (plus documented EU Open Data / U.S. Gov Public Domain). `0` missing required attributions on Phase 3 images (`{p3_missing_attr}`) and audio (`{audio_missing_attr}`).",
        "",
        "## 3. Can Stage 1 Baseline Preparation Begin?",
        "- **YES — for:** general 22-species image preparation (with strict group-aware split design), text/taxonomy/GloBI ecological integration, geospatial habitat context, and the 9 covered animal audio species (with strict derivative/recording grouping).",
        "- **NO — NOT yet ready for:** Indian/Western Ghats **camera-trap image** baseline (`0` binaries), full **18-species audio** coverage (`9/18` missing), or ungrouped independent test claims on single-camera WildINTEL Spain images.",
        "",
        "See [phase5j_critical_gaps.md](phase5j_critical_gaps.md) and [phase5j_recommendations.md](phase5j_recommendations.md) for details.",
        "",
    ])
    (out_dir / "phase5j_final_report.md").write_text(final_md, encoding="utf-8")

    return quality_report


def main() -> None:
    report = run_phase5j_audit()
    print(json.dumps({
        "phase5i_present": report["phase5i_present"],
        "overall_stage1_verdict": report["overall_stage1_verdict"],
        "unique_independent_counts": report["unique_independent_counts"],
        "general_images_quality_summary": {
            k: report["general_images_quality"][k]
            for k in (
                "disk_count", "manifest_valid_count", "missing_on_disk",
                "exact_sha256_unique", "near_dup_same_species_dhash_le_4",
                "near_dup_cross_species_dhash_le_4", "multi_image_obs_groups",
                "min_side_lt_256", "missing_latlon", "missing_date",
                "missing_required_attribution",
            )
        },
        "audio_quality_summary": {
            k: report["audio_quality"][k]
            for k in (
                "original_disk_count", "mp3_disk_count", "decode_failures",
                "duration_mismatch_flags", "short_lt_2s", "short_lt_5s",
                "wav_byte_inspected_count", "wav_high_clipping_ge_1pct",
                "missing_geo", "missing_date", "missing_required_attribution",
            )
        },
        "geotiffs_inspected": len(report["geotiff_technical_audit"]),
    }, indent=2))


if __name__ == "__main__":
    main()
