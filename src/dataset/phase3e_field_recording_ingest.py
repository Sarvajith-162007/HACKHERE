"""Phase 3E: Safety-enforced validation & MP3 ingest helper for future field recordings.

NOT executed automatically on synthetic data. Call only once genuine, authorized,
contributor-supplied recordings are placed under datasets/audio/field_recordings/
with a completed metadata CSV matching phase3e_recording_metadata_template.csv.
"""

from __future__ import annotations

import csv
import shutil
from pathlib import Path
from typing import Any

from src.dataset.acquisition_preview import APPROVED_LICENCES, normalize_licence
from src.dataset.audio_acquisition import detect_audio_format_and_duration
from src.dataset.phase3d_mp3_conversion import (
    ENCODING_BITRATE_KBPS,
    ENCODING_SAMPLE_RATE,
    _vlc_convert_to_mp3,
    _vlc_verify_decodable,
    find_vlc_executable,
    parse_mp3_frames,
)
from src.dataset.taxonomy_mapper import validate_taxonomy
from src.preprocessing.image_validator import compute_sha256
from src.utils.path_manager import PathManager


def validate_field_recording_metadata(row: dict[str, str]) -> tuple[bool, str]:
    """Validate rights, species identity, and required provenance for one field recording."""
    rec_id = (row.get("recording_id") or "").strip()
    if not rec_id:
        return False, "missing_recording_id"

    if (row.get("validation_status") or "").strip().lower() == "unverified":
        return False, "unverified_identification"

    if (row.get("identification_confidence") or "").strip().lower() not in {"high", "medium"}:
        return False, "low_or_missing_identification_confidence"

    if (row.get("direct_visual_observation") or "").strip().lower() not in {"yes", "true"}:
        return False, "missing_direct_visual_observation"

    if not (row.get("identification_evidence") or "").strip():
        return False, "missing_identification_evidence"

    if (row.get("permission_confirmed") or "").strip().lower() not in {"yes", "true"}:
        return False, "rights_holder_permission_not_confirmed"

    norm_lic, lic_status = normalize_licence(row.get("licence_permitted"))
    if lic_status != "approved" or norm_lic not in APPROVED_LICENCES:
        return False, f"disallowed_licence:{norm_lic}"

    if norm_lic in {"CC-BY", "CC-BY-SA"} and not (row.get("attribution_text") or "").strip():
        return False, "missing_required_attribution"

    tax = validate_taxonomy(
        row.get("scientific_name", ""),
        "animals",
        row.get("animal_category", ""),
    )
    if not tax.is_valid:
        return False, f"invalid_taxonomy:{tax.reason}"

    return True, "ok"


def ingest_field_recording(
    pm: PathManager,
    row: dict[str, str],
    vlc_exe: Path | None = None,
) -> dict[str, Any]:
    """Validate one real field recording, preserve original, and create a separate MP3."""
    ok_meta, reason = validate_field_recording_metadata(row)
    if not ok_meta:
        return {"status": "rejected", "reason": reason, "recording_id": row.get("recording_id", "")}

    orig_path = pm.ensure_within_root(pm.root / row["original_file_path"])
    ok_aud, det_fmt, src_dur, _dur_src, notes = detect_audio_format_and_duration(orig_path)
    if not ok_aud:
        return {"status": "invalid_audio", "reason": notes, "recording_id": row["recording_id"]}

    encoder = vlc_exe or find_vlc_executable()
    if encoder is None:
        raise RuntimeError("VLC executable not found; cannot convert field recording to MP3.")

    orig_sha = compute_sha256(orig_path)
    sp_folder = row["scientific_name"].strip().replace(" ", "_")
    safe_id = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in row["recording_id"])
    dest_dir = pm.ensure_within_root(pm.datasets_dir / "audio" / "mp3" / row["animal_category"] / sp_folder)
    dest_dir.mkdir(parents=True, exist_ok=True)
    final_mp3 = pm.ensure_within_root(dest_dir / f"{safe_id}.mp3")
    if final_mp3.exists():
        return {"status": "skipped_existing", "reason": "output_already_exists", "output_path": pm.relative_posix(final_mp3)}

    tmp_dir = pm.datasets_dir / "tmp_field_3e"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_mp3 = tmp_dir / f"{safe_id}.tmp.mp3"
    try:
        if det_fmt == "MP3":
            shutil.copy2(orig_path, tmp_mp3)
        else:
            ok_conv, conv_err = _vlc_convert_to_mp3(
                encoder, orig_path, tmp_mp3, bitrate_kbps=ENCODING_BITRATE_KBPS, sample_rate=ENCODING_SAMPLE_RATE
            )
            if not ok_conv:
                return {"status": "conversion_failed", "reason": conv_err, "recording_id": row["recording_id"]}

        info = parse_mp3_frames(tmp_mp3)
        ok_dec, dec_err = _vlc_verify_decodable(encoder, tmp_mp3, tmp_dir / f"{safe_id}.chk.wav")
        if not info["is_valid_mp3"] or not ok_dec:
            return {"status": "validation_failed", "reason": dec_err if not ok_dec else info["reason"]}

        out_sha = compute_sha256(tmp_mp3)
        shutil.move(str(tmp_mp3), str(final_mp3))
        return {
            "status": "ingested_valid_mp3",
            "recording_id": row["recording_id"],
            "original_format": det_fmt,
            "original_sha256": orig_sha,
            "original_duration_seconds": src_dur,
            "mp3_relative_path": pm.relative_posix(final_mp3),
            "mp3_sha256": out_sha,
            "mp3_duration_seconds": info["duration_seconds"],
        }
    finally:
        tmp_mp3.unlink(missing_ok=True)
        if tmp_dir.exists() and not any(tmp_dir.iterdir()):
            tmp_dir.rmdir()
