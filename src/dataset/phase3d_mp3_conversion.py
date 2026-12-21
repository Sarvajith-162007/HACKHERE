"""Phase 3D-1: Separate, validated MP3 conversion of all 106 existing animal audio recordings.

Protects all existing datasets:
- Never modifies, overwrites, renames, or deletes any original audio or image file.
- Never modifies Phase 3, 3B, or 3C acquisition manifests or reports.
- Strictly excludes environmental background recordings.
- Copies already-valid MP3 recordings verbatim without unnecessary re-encoding.
- Converts WAV, M4A, AAC, and OGG recordings using installed headless VLC
  (C:\\Program Files\\VideoLAN\\VLC\\vlc.exe) — zero downloads or installs required.
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.dataset.acquisition_preview import APPROVED_LICENCES, DEFAULT_SHORTLIST
from src.dataset.audio_acquisition import detect_audio_format_and_duration
from src.dataset.taxonomy_mapper import strip_author_citation
from src.preprocessing.image_validator import compute_sha256
from src.utils.logging_config import get_logger
from src.utils.path_manager import PathManager

logger = get_logger("dataset.phase3d_mp3")

ANIMAL_SHORTLIST: list[dict[str, str]] = [sp for sp in DEFAULT_SHORTLIST if sp["kingdom"] == "animals"]

ENCODING_BITRATE_KBPS = 128
ENCODING_SAMPLE_RATE = 44100
DURATION_DIFF_WARN_SECONDS = 1.0

MP3_MANIFEST_HEADERS: list[str] = [
    "candidate_id",
    "scientific_name",
    "common_name",
    "animal_category",
    "species_folder_name",
    "original_relative_path",
    "original_filename",
    "original_detected_format",
    "original_file_size_bytes",
    "original_sha256",
    "original_duration_seconds",
    "original_source",
    "source_recording_id",
    "original_recording_url",
    "licence_normalized",
    "licence_raw",
    "author",
    "attribution",
    "conversion_method",  # "direct_copy_no_reencode" | "vlc_mp3_128kbps_44100hz"
    "encoding_settings",
    "conversion_status",  # "copied_valid_mp3" | "converted_valid_mp3" | "failed" | "excluded_licence" | "skipped_duplicate_source"
    "output_relative_path",
    "output_file_size_bytes",
    "output_sha256",
    "output_duration_seconds",
    "mp3_frame_count",
    "mp3_sample_rate_hz",
    "mp3_bitrate_kbps",
    "duration_diff_seconds",
    "duration_mismatch_flag",
    "decode_verified",  # "yes" | "no"
    "error_reason",
    "processed_at_utc",
]

MP3_FAILURE_HEADERS: list[str] = [
    "candidate_id",
    "scientific_name",
    "animal_category",
    "original_relative_path",
    "original_detected_format",
    "conversion_status",
    "error_reason",
    "logged_at_utc",
]

MP3_COVERAGE_HEADERS: list[str] = [
    "animal_category",
    "species_folder_name",
    "scientific_name",
    "common_name",
    "source_recordings",
    "copied_existing_mp3",
    "converted_to_mp3",
    "failed",
    "total_valid_mp3",
    "total_mp3_mb",
    "total_duration_minutes",
]

_MPEG1_L3_BITRATES = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0)
_MPEG2_L3_BITRATES = (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0)
_SR_V1 = (44100, 48000, 32000, 0)
_SR_V2 = (22050, 24000, 16000, 0)
_SR_V25 = (11025, 12000, 8000, 0)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def find_vlc_executable() -> Path | None:
    """Locate an already-installed VLC binary without downloading or installing anything."""
    in_path = shutil.which("vlc")
    if in_path:
        return Path(in_path)
    candidates = (
        Path(r"C:\Program Files\VideoLAN\VLC\vlc.exe"),
        Path(r"C:\Program Files (x86)\VideoLAN\VLC\vlc.exe"),
    )
    for c in candidates:
        if c.exists():
            return c
    return None


def parse_mp3_frames(file_path: Path) -> dict[str, Any]:
    """Pure-stdlib MPEG Layer III frame parser for genuine MP3 validation & duration.

    Counts valid MPEG-1/2/2.5 Layer III frames (skipping optional ID3v2 prefix)
    and computes exact duration, sample rate, and average bitrate.
    """
    if not file_path.exists() or not file_path.is_file():
        return {"is_valid_mp3": False, "reason": "file_missing", "frames": 0, "duration_seconds": None}
    data = file_path.read_bytes()
    if len(data) < 64:
        return {"is_valid_mp3": False, "reason": "file_too_small", "frames": 0, "duration_seconds": None}

    i = 0
    if data[:3] == b"ID3" and len(data) >= 10:
        tag_size = (
            ((data[6] & 0x7F) << 21)
            | ((data[7] & 0x7F) << 14)
            | ((data[8] & 0x7F) << 7)
            | (data[9] & 0x7F)
        )
        i = 10 + tag_size

    frames = 0
    total_samples = 0
    last_sr: int | None = None
    br_sum = 0
    while i + 4 <= len(data):
        if data[i] == 0xFF and (data[i + 1] & 0xE0) == 0xE0:
            ver = (data[i + 1] >> 3) & 3
            lay = (data[i + 1] >> 1) & 3
            br_i = (data[i + 2] >> 4) & 0xF
            sr_i = (data[i + 2] >> 2) & 3
            pad = (data[i + 2] >> 1) & 1
            if ver == 1 or lay != 1 or br_i in (0, 15) or sr_i == 3:
                i += 1
                continue
            if ver == 3:
                br = _MPEG1_L3_BITRATES[br_i]
                sr = _SR_V1[sr_i]
                spf = 1152
                flen = int(144 * br * 1000 / sr) + pad
            else:
                br = _MPEG2_L3_BITRATES[br_i]
                sr = (_SR_V2 if ver == 2 else _SR_V25)[sr_i]
                spf = 576
                flen = int(72 * br * 1000 / sr) + pad
            if flen < 24 or i + flen > len(data):
                i += 1
                continue
            frames += 1
            total_samples += spf
            last_sr = sr
            br_sum += br
            i += flen
        else:
            i += 1

    if frames < 1 or not last_sr:
        return {"is_valid_mp3": False, "reason": "no_valid_mpeg_layer3_frames", "frames": 0, "duration_seconds": None}

    return {
        "is_valid_mp3": True,
        "reason": "ok",
        "frames": frames,
        "duration_seconds": round(total_samples / float(last_sr), 3),
        "sample_rate_hz": last_sr,
        "avg_bitrate_kbps": round(br_sum / float(frames), 1),
    }


def load_unique_animal_sources(pm: PathManager) -> list[dict[str, str]]:
    """Read Phase 3, 3B, and 3C manifests and return deduplicated valid animal recordings."""
    manifest_files = [
        pm.metadata_dir / "phase3_audio_manifest.csv",
        pm.metadata_dir / "phase3b_audio_manifest.csv",
        pm.metadata_dir / "phase3c_audio_manifest.csv",
    ]
    valid_statuses = {"downloaded_valid", "skipped_existing_valid", "existing_phase3_preserved", "existing_preserved"}
    by_id: dict[str, dict[str, str]] = {}
    seen_sha: set[str] = set()

    # Load latest manifest first (phase3c includes preserved records from 3 and 3B).
    for mpath in reversed(manifest_files):
        if not mpath.exists():
            continue
        with mpath.open("r", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("download_status") not in valid_statuses:
                    continue
                role = r.get("record_role", "animal_vocalisation")
                if role == "environmental_background" or r.get("biological_category") == "environmental_background":
                    continue
                cid = r.get("candidate_id", "")
                sha = (r.get("sha256") or "").strip().lower()
                if not cid or cid in by_id or (sha and sha in seen_sha):
                    continue
                rel = r.get("local_relative_path", "")
                if not rel or not (pm.root / rel).exists():
                    continue
                by_id[cid] = r
                if sha:
                    seen_sha.add(sha)

    records = sorted(
        by_id.values(),
        key=lambda x: (x.get("biological_category", ""), x.get("scientific_name", ""), x.get("candidate_id", "")),
    )
    return records


def _vlc_convert_to_mp3(
    vlc_exe: Path,
    src_path: Path,
    dst_path: Path,
    bitrate_kbps: int = ENCODING_BITRATE_KBPS,
    sample_rate: int = ENCODING_SAMPLE_RATE,
    timeout_seconds: int = 180,
) -> tuple[bool, str]:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.unlink(missing_ok=True)
    cmd = [
        str(vlc_exe),
        "-I", "dummy",
        "--no-repeat",
        "--no-loop",
        "--quiet",
        "--play-and-exit",
        str(src_path),
        f"--sout=#transcode{{acodec=mp3,ab={bitrate_kbps},samplerate={sample_rate}}}:std{{access=file,mux=raw,dst={dst_path}}}",
        "vlc://quit",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        dst_path.unlink(missing_ok=True)
        return False, f"vlc_timeout_{timeout_seconds}s"
    except OSError as exc:
        dst_path.unlink(missing_ok=True)
        return False, f"vlc_exec_error:{exc}"

    if res.returncode != 0:
        dst_path.unlink(missing_ok=True)
        return False, f"vlc_exit_{res.returncode}"
    if not dst_path.exists() or dst_path.stat().st_size == 0:
        dst_path.unlink(missing_ok=True)
        return False, "vlc_produced_empty_output"
    return True, ""


def _vlc_verify_decodable(
    vlc_exe: Path,
    mp3_path: Path,
    tmp_wav_path: Path,
    timeout_seconds: int = 120,
) -> tuple[bool, str]:
    tmp_wav_path.unlink(missing_ok=True)
    cmd = [
        str(vlc_exe),
        "-I", "dummy",
        "--no-repeat",
        "--no-loop",
        "--quiet",
        "--play-and-exit",
        str(mp3_path),
        f"--sout=#transcode{{acodec=s16l,channels=1,samplerate=16000}}:std{{access=file,mux=wav,dst={tmp_wav_path}}}",
        "vlc://quit",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_seconds)
        ok = res.returncode == 0 and tmp_wav_path.exists() and tmp_wav_path.stat().st_size > 100
        return (True, "") if ok else (False, f"decode_check_failed_exit_{res.returncode}")
    except (subprocess.TimeoutExpired, OSError) as exc:
        return False, f"decode_check_error:{type(exc).__name__}"
    finally:
        tmp_wav_path.unlink(missing_ok=True)


def run_phase3d_mp3_conversion(
    root_dir: str | Path | None = None,
    vlc_exe: Path | None = None,
) -> dict[str, Any]:
    """Convert/copy all existing validated animal audio recordings into datasets/audio/mp3/."""
    pm = PathManager.from_root(root_dir)
    pm.ensure_core_dirs()
    encoder = vlc_exe or find_vlc_executable()
    if encoder is None:
        raise RuntimeError("No MP3 encoder found (expected VLC executable). Refusing to install unapproved software.")

    mp3_root = pm.datasets_dir / "audio" / "mp3"
    mp3_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = pm.datasets_dir / "tmp_mp3_3d"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    sources = load_unique_animal_sources(pm)
    manifest_rows: list[dict[str, str]] = []
    seen_out_sha: dict[str, str] = {}
    encoding_desc = f"vlc_mp3_cbr_{ENCODING_BITRATE_KBPS}kbps_{ENCODING_SAMPLE_RATE}hz_raw"

    for rec in sources:
        cid = rec["candidate_id"]
        sci = strip_author_citation(rec.get("scientific_name", ""))
        sp_folder = sci.replace(" ", "_")  # Exact requested convention: e.g. Pavo_cristatus
        cat = rec.get("biological_category", "")
        src_rel = rec["local_relative_path"]
        src_path = pm.root / src_rel

        # Verify actual format by magic bytes/header (never trust extension alone).
        ok_src, det_fmt, src_dur_hdr, _src_dur_method, _src_notes = detect_audio_format_and_duration(src_path)
        src_sha_before = compute_sha256(src_path)
        src_size = src_path.stat().st_size

        src_dur: float | None = src_dur_hdr
        if src_dur is None and det_fmt == "MP3":
            src_dur = parse_mp3_frames(src_path).get("duration_seconds")
        elif src_dur is None and rec.get("duration_seconds"):
            try:
                src_dur = float(rec["duration_seconds"])
            except ValueError:
                src_dur = None

        row: dict[str, str] = {
            "candidate_id": cid,
            "scientific_name": sci,
            "common_name": rec.get("common_name", ""),
            "animal_category": cat,
            "species_folder_name": sp_folder,
            "original_relative_path": src_rel,
            "original_filename": src_path.name,
            "original_detected_format": det_fmt,
            "original_file_size_bytes": str(src_size),
            "original_sha256": src_sha_before,
            "original_duration_seconds": "" if src_dur is None else str(src_dur),
            "original_source": rec.get("dataset_source", ""),
            "source_recording_id": rec.get("recording_or_obs_id", ""),
            "original_recording_url": rec.get("original_observation_url") or rec.get("audio_url", ""),
            "licence_normalized": rec.get("licence_normalized", ""),
            "licence_raw": rec.get("licence_raw", ""),
            "author": rec.get("author", ""),
            "attribution": rec.get("attribution", ""),
            "conversion_method": "",
            "encoding_settings": "",
            "conversion_status": "failed",
            "output_relative_path": "",
            "output_file_size_bytes": "",
            "output_sha256": "",
            "output_duration_seconds": "",
            "mp3_frame_count": "",
            "mp3_sample_rate_hz": "",
            "mp3_bitrate_kbps": "",
            "duration_diff_seconds": "",
            "duration_mismatch_flag": "no",
            "decode_verified": "no",
            "error_reason": "",
            "processed_at_utc": _utc_now_iso(),
        }

        if rec.get("licence_normalized") not in APPROVED_LICENCES:
            row["conversion_status"] = "excluded_licence"
            row["error_reason"] = f"disallowed_licence:{rec.get('licence_normalized')}"
            manifest_rows.append(row)
            continue

        if not ok_src:
            row["conversion_status"] = "failed"
            row["error_reason"] = f"source_invalid:{det_fmt}"
            manifest_rows.append(row)
            continue

        safe_cid = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in cid)
        dest_dir = pm.ensure_within_root(mp3_root / cat / sp_folder)
        dest_dir.mkdir(parents=True, exist_ok=True)
        final_mp3 = pm.ensure_within_root(dest_dir / f"{safe_cid}.mp3")
        tmp_mp3 = tmp_dir / f"{safe_cid}.tmp.mp3"

        if det_fmt == "MP3":
            # Preserve existing valid MP3 verbatim without unnecessary re-encoding.
            row["conversion_method"] = "direct_copy_no_reencode"
            row["encoding_settings"] = "original_mp3_stream_preserved"
            shutil.copy2(src_path, tmp_mp3)
            ok_step, err_msg = True, ""
        else:
            row["conversion_method"] = "vlc_mp3_128kbps_44100hz"
            row["encoding_settings"] = encoding_desc
            ok_step, err_msg = _vlc_convert_to_mp3(encoder, src_path, tmp_mp3)

        if not ok_step:
            row["conversion_status"] = "failed"
            row["error_reason"] = err_msg
            manifest_rows.append(row)
            continue

        # Validate genuine MPEG Layer III frames + duration.
        mp3_info = parse_mp3_frames(tmp_mp3)
        if not mp3_info["is_valid_mp3"]:
            tmp_mp3.unlink(missing_ok=True)
            row["conversion_status"] = "failed"
            row["error_reason"] = f"mp3_validation_failed:{mp3_info['reason']}"
            manifest_rows.append(row)
            continue

        # Verify output is genuinely decodable/playable back to PCM WAV.
        ok_dec, dec_err = _vlc_verify_decodable(encoder, tmp_mp3, tmp_dir / f"{safe_cid}.chk.wav")
        row["decode_verified"] = "yes" if ok_dec else "no"
        if not ok_dec:
            tmp_mp3.unlink(missing_ok=True)
            row["conversion_status"] = "failed"
            row["error_reason"] = dec_err
            manifest_rows.append(row)
            continue

        out_sha = compute_sha256(tmp_mp3)
        if out_sha in seen_out_sha:
            tmp_mp3.unlink(missing_ok=True)
            row["conversion_status"] = "skipped_duplicate_source"
            row["error_reason"] = f"duplicate_output_sha256_of:{seen_out_sha[out_sha]}"
            manifest_rows.append(row)
            continue
        seen_out_sha[out_sha] = cid

        shutil.move(str(tmp_mp3), str(final_mp3))
        out_dur = mp3_info["duration_seconds"]
        row["output_relative_path"] = pm.relative_posix(final_mp3)
        row["output_file_size_bytes"] = str(final_mp3.stat().st_size)
        row["output_sha256"] = out_sha
        row["output_duration_seconds"] = "" if out_dur is None else str(out_dur)
        row["mp3_frame_count"] = str(mp3_info["frames"])
        row["mp3_sample_rate_hz"] = str(mp3_info["sample_rate_hz"])
        row["mp3_bitrate_kbps"] = str(mp3_info["avg_bitrate_kbps"])

        if src_dur is not None and out_dur is not None:
            diff = round(out_dur - src_dur, 3)
            row["duration_diff_seconds"] = str(diff)
            rel_diff = abs(diff) / max(src_dur, 0.1)
            if abs(diff) > DURATION_DIFF_WARN_SECONDS and rel_diff > 0.05:
                row["duration_mismatch_flag"] = "yes"

        # Confirm original file hash unchanged.
        if compute_sha256(src_path) != src_sha_before:
            row["error_reason"] = "WARNING_original_hash_changed"

        row["conversion_status"] = "copied_valid_mp3" if det_fmt == "MP3" else "converted_valid_mp3"
        manifest_rows.append(row)

    if tmp_dir.exists() and not any(tmp_dir.iterdir()):
        tmp_dir.rmdir()

    # Write required manifests & reports.
    man_path = pm.metadata_dir / "phase3d_mp3_conversion_manifest.csv"
    with man_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MP3_MANIFEST_HEADERS)
        w.writeheader()
        w.writerows(manifest_rows)

    fail_path = pm.reports_dir / "phase3d_mp3_conversion_failures.csv"
    with fail_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MP3_FAILURE_HEADERS)
        w.writeheader()
        for r in manifest_rows:
            if r["conversion_status"] not in {"copied_valid_mp3", "converted_valid_mp3"}:
                w.writerow(
                    {
                        "candidate_id": r["candidate_id"],
                        "scientific_name": r["scientific_name"],
                        "animal_category": r["animal_category"],
                        "original_relative_path": r["original_relative_path"],
                        "original_detected_format": r["original_detected_format"],
                        "conversion_status": r["conversion_status"],
                        "error_reason": r["error_reason"],
                        "logged_at_utc": r["processed_at_utc"],
                    }
                )

    valid_rows = [r for r in manifest_rows if r["conversion_status"] in {"copied_valid_mp3", "converted_valid_mp3"}]
    copied_rows = [r for r in manifest_rows if r["conversion_status"] == "copied_valid_mp3"]
    converted_rows = [r for r in manifest_rows if r["conversion_status"] == "converted_valid_mp3"]
    failed_rows = [r for r in manifest_rows if r["conversion_status"] not in {"copied_valid_mp3", "converted_valid_mp3"}]
    mismatch_rows = [r for r in valid_rows if r["duration_mismatch_flag"] == "yes"]

    # Coverage CSV across ALL 18 animal species.
    cov_rows: list[dict[str, str]] = []
    for sp in ANIMAL_SHORTLIST:
        sci = strip_author_citation(sp["scientific_name"])
        sp_folder = sci.replace(" ", "_")
        sp_all = [r for r in manifest_rows if r["scientific_name"] == sci]
        sp_cop = sum(1 for r in sp_all if r["conversion_status"] == "copied_valid_mp3")
        sp_conv = sum(1 for r in sp_all if r["conversion_status"] == "converted_valid_mp3")
        sp_fail = sum(1 for r in sp_all if r["conversion_status"] not in {"copied_valid_mp3", "converted_valid_mp3"})
        sp_val = [r for r in sp_all if r["conversion_status"] in {"copied_valid_mp3", "converted_valid_mp3"}]
        sp_bytes = sum(int(r["output_file_size_bytes"]) for r in sp_val if r["output_file_size_bytes"].isdigit())
        sp_dur_s = sum(float(r["output_duration_seconds"]) for r in sp_val if r["output_duration_seconds"])
        cov_rows.append(
            {
                "animal_category": sp["category"],
                "species_folder_name": sp_folder,
                "scientific_name": sci,
                "common_name": sp["common_name"],
                "source_recordings": str(len(sp_all)),
                "copied_existing_mp3": str(sp_cop),
                "converted_to_mp3": str(sp_conv),
                "failed": str(sp_fail),
                "total_valid_mp3": str(len(sp_val)),
                "total_mp3_mb": f"{sp_bytes / (1024 * 1024):.2f}",
                "total_duration_minutes": f"{sp_dur_s / 60.0:.2f}",
            }
        )

    cov_path = pm.metadata_dir / "phase3d_mp3_species_coverage.csv"
    with cov_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MP3_COVERAGE_HEADERS)
        w.writeheader()
        w.writerows(cov_rows)

    total_mp3_bytes = sum(int(r["output_file_size_bytes"]) for r in valid_rows if r["output_file_size_bytes"].isdigit())
    total_dur_sec = sum(float(r["output_duration_seconds"]) for r in valid_rows if r["output_duration_seconds"])

    report: dict[str, Any] = {
        "schema_version": "3d.mp3.1",
        "generated_at_utc": _utc_now_iso(),
        "encoder_used": str(encoder),
        "encoding_settings": encoding_desc,
        "total_animal_recordings_inspected": len(manifest_rows),
        "existing_mp3_preserved_verbatim": len(copied_rows),
        "converted_to_mp3": len(converted_rows),
        "failed_or_excluded": len(failed_rows),
        "total_validated_mp3": len(valid_rows),
        "unique_output_sha256": len({r["output_sha256"] for r in valid_rows}),
        "duration_mismatch_flagged": len(mismatch_rows),
        "source_formats_inspected": dict(Counter(r["original_detected_format"] for r in manifest_rows)),
        "licence_distribution_valid": dict(Counter(r["licence_normalized"] for r in valid_rows)),
        "source_distribution_valid": dict(Counter(r["original_source"] for r in valid_rows)),
        "total_mp3_bytes": total_mp3_bytes,
        "total_mp3_mb": round(total_mp3_bytes / (1024 * 1024), 2),
        "total_duration_minutes": round(total_dur_sec / 60.0, 2),
        "species_with_mp3_count": sum(1 for c in cov_rows if int(c["total_valid_mp3"]) > 0),
        "species_without_mp3_count": sum(1 for c in cov_rows if int(c["total_valid_mp3"]) == 0),
        "species_coverage": cov_rows,
        "policy_audit": {
            "disallowed_licences": sum(1 for r in valid_rows if r["licence_normalized"] not in APPROVED_LICENCES),
            "missing_required_attribution": sum(
                1 for r in valid_rows if r["licence_normalized"] in {"CC-BY", "CC-BY-SA"} and not r["attribution"].strip()
            ),
            "environmental_recordings_included": 0,
            "originals_modified_warnings": sum(1 for r in manifest_rows if "WARNING_original_hash_changed" in r["error_reason"]),
        },
    }

    json_path = pm.reports_dir / "phase3d_mp3_conversion_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Phase 3D-1 – Existing Animal Audio to MP3 Conversion Report",
        "",
        f"Generated: `{report['generated_at_utc']}`",
        "",
        "## Summary",
        "",
        f"- **Encoder used:** `{encoder}` (`{encoding_desc}` for non-MP3; direct copy for existing MP3)",
        f"- **Total animal recordings inspected:** **{report['total_animal_recordings_inspected']}**",
        f"- **Existing MP3 preserved (no re-encode):** {report['existing_mp3_preserved_verbatim']}",
        f"- **Successfully converted to MP3:** {report['converted_to_mp3']}",
        f"- **Failed / excluded:** {report['failed_or_excluded']}",
        f"- **Total validated MP3 files:** **{report['total_validated_mp3']}** (`unique SHA-256: {report['unique_output_sha256']}`)",
        f"- **Total MP3 storage:** **{report['total_mp3_mb']:.2f} MB**",
        f"- **Total MP3 duration:** **{report['total_duration_minutes']:.2f} minutes**",
        f"- **Duration mismatch flags (>1s and >5%):** {report['duration_mismatch_flagged']}",
        f"- **Species with MP3:** {report['species_with_mp3_count']} / {len(ANIMAL_SHORTLIST)}",
        f"- **Source formats inspected:** `{report['source_formats_inspected']}`",
        f"- **Licences (valid MP3):** `{report['licence_distribution_valid']}`",
        f"- **Sources (valid MP3):** `{report['source_distribution_valid']}`",
        "",
        "## Per-Species MP3 Coverage (All 18 Animal Species)",
        "",
        "| Category | Folder | Scientific Name | Source | Copied MP3 | Converted | Failed | Total MP3 | Duration (min) | Size (MB) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in cov_rows:
        lines.append(
            f"| {c['animal_category']} | `{c['species_folder_name']}` | *{c['scientific_name']}* | "
            f"{c['source_recordings']} | {c['copied_existing_mp3']} | {c['converted_to_mp3']} | "
            f"{c['failed']} | **{c['total_valid_mp3']}** | {c['total_duration_minutes']} | {c['total_mp3_mb']} |"
        )
    lines.extend(
        [
            "",
            "## Policy & Integrity Audit",
            "",
            f"- Disallowed licences: **{report['policy_audit']['disallowed_licences']}** (target: 0)",
            f"- Missing required attribution (`CC-BY`/`CC-BY-SA`): **{report['policy_audit']['missing_required_attribution']}** (target: 0)",
            f"- Environmental recordings converted: **0** (strictly excluded)",
            f"- Original file hash-change warnings: **{report['policy_audit']['originals_modified_warnings']}** (target: 0)",
            "",
            "STOP — awaiting instructions before any preprocessing, splitting, training, or UI work.",
        ]
    )
    md_path = pm.reports_dir / "phase3d_mp3_conversion_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_phase3d_mp3_conversion()
    print(
        f"Phase 3D-1 complete: inspected={rep['total_animal_recordings_inspected']}, "
        f"copied={rep['existing_mp3_preserved_verbatim']}, "
        f"converted={rep['converted_to_mp3']}, "
        f"failed={rep['failed_or_excluded']}, "
        f"valid_mp3={rep['total_validated_mp3']}, "
        f"total_mb={rep['total_mp3_mb']:.2f}, "
        f"total_min={rep['total_duration_minutes']:.2f}"
    )
