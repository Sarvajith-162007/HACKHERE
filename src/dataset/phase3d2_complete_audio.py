"""Phase 3D-2: Exhaustive 9-species documentation + cautious single-worker TSA retry + MP3 conversion.

Safeguards:
- Preserves all 4,245 images, 106 original animal audio files, 3 env files, and 106 existing MP3 files.
- Retries ONLY the 40 approved audioBlast:TSA ConnectionError records from Phase 3C.
- Strictly excludes the 7 TSA records exceeding 40 MB.
- Single worker with gentle delays (2.0s) between requests; zero Xeno-canto API traffic.
- Converts every newly recovered valid WAV to separate MP3 (128 kbps, 44.1 kHz) via installed VLC,
  validates MPEG Layer III frames + decode-back playability.
- Records full evidence for the 9 uncovered species without fabricating or substituting recordings.
"""

from __future__ import annotations

import csv
import json
import shutil
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from src.dataset.acquisition_preview import APPROVED_LICENCES, DEFAULT_SHORTLIST
from src.dataset.audio_acquisition import (
    _FORMAT_TO_EXT,
    _download_audio_file,
    detect_audio_format_and_duration,
)
from src.dataset.phase3d_mp3_conversion import (
    ENCODING_BITRATE_KBPS,
    ENCODING_SAMPLE_RATE,
    _vlc_convert_to_mp3,
    _vlc_verify_decodable,
    find_vlc_executable,
    parse_mp3_frames,
)
from src.dataset.taxonomy_mapper import strip_author_citation
from src.preprocessing.image_validator import compute_sha256
from src.utils.logging_config import get_logger
from src.utils.path_manager import PathManager

logger = get_logger("dataset.phase3d2")

ANIMAL_SHORTLIST: list[dict[str, str]] = [sp for sp in DEFAULT_SHORTLIST if sp["kingdom"] == "animals"]
PRIORITY_9_SPECIES: tuple[str, ...] = (
    "Jamides celeno",
    "Leptosia nina",
    "Neptis hylas",
    "Oreochromis niloticus",
    "Ocypode ceratophthalmus",
    "Etroplus suratensis",
    "Calotes versicolor",
    "Calotes calotes",
    "Varanus bengalensis",
)

USER_AGENT = (
    "HACKHERE-BeyondTheCanopy/0.8 (OOTY HACKS 2026 cautious single-worker TSA retry; "
    "CC0/CC-BY/CC-BY-SA only, no Xeno-canto API)"
)

MANIFEST_HEADERS: list[str] = [
    "candidate_id",
    "origin",  # "existing_phase3d1" | "new_phase3d2_tsa_retry"
    "species_id",
    "animal_category",
    "species_folder_name",
    "scientific_name",
    "common_name",
    "dataset_source",
    "source_recording_id",
    "original_recording_url",
    "audio_url",
    "licence_normalized",
    "licence_raw",
    "author",
    "attribution",
    "original_format",
    "original_relative_path",
    "original_file_size_bytes",
    "original_sha256",
    "original_duration_seconds",
    "mp3_relative_path",
    "mp3_file_size_bytes",
    "mp3_sha256",
    "mp3_duration_seconds",
    "mp3_frame_count",
    "mp3_decode_verified",
    "status",  # "existing_preserved" | "recovered_and_converted_mp3" | "skipped_duplicate" | "failed_download" | "invalid_audio" | "failed_mp3_conversion" | "excluded"
    "http_status",
    "error_or_reason",
    "updated_at_utc",
]

CANDIDATE_HEADERS: list[str] = [
    "candidate_id",
    "group",  # "tsa_retry_40" | "tsa_excluded_over_40mb" | "priority9_search_evidence"
    "scientific_name",
    "animal_category",
    "dataset_source",
    "source_recording_id",
    "audio_url",
    "licence_normalized",
    "eligibility",  # "eligible_retry" | "excluded_over_40mb" | "excluded_disallowed_licence" | "excluded_non_biological" | "excluded_unrelated_species"
    "reason",
]

COVERAGE_HEADERS: list[str] = [
    "animal_category",
    "species_folder_name",
    "scientific_name",
    "common_name",
    "existing_mp3",
    "new_3d2_mp3",
    "total_valid_mp3",
    "total_original_recordings",
    "has_mp3_coverage",
    "total_mp3_mb",
    "total_duration_minutes",
    "coverage_note",
]

FAILURE_HEADERS: list[str] = [
    "candidate_id",
    "scientific_name",
    "animal_category",
    "dataset_source",
    "audio_url",
    "status",
    "http_status",
    "error_or_reason",
    "logged_at_utc",
]

MAX_TSA_FILE_BYTES = 40 * 1024 * 1024


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def select_tsa_retry_records(pm: PathManager) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Select ONLY the 40 approved TSA ConnectionError rows; exclude the 7 >40 MB rows."""
    excl_path = pm.reports_dir / "phase3c_audio_exclusions.csv"
    man_path = pm.metadata_dir / "phase3c_audio_manifest.csv"
    meta_by_id: dict[str, dict[str, str]] = {}
    if man_path.exists():
        with man_path.open("r", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                meta_by_id[r["candidate_id"]] = r

    retry_rows: list[dict[str, str]] = []
    over_40mb_rows: list[dict[str, str]] = []
    with excl_path.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("dataset_source") != "audioBlast:TSA" or r.get("download_status") != "failed":
                continue
            reason = r.get("reason", "")
            if r.get("licence_normalized") not in APPROVED_LICENCES:
                continue
            if "exceeded_max_bytes" in reason:
                over_40mb_rows.append(meta_by_id.get(r["candidate_id"], r))
            elif "ConnectionError" in reason:
                retry_rows.append(meta_by_id.get(r["candidate_id"], r))
    return retry_rows, over_40mb_rows


def _build_priority9_evidence(pm: PathManager) -> list[dict[str, str]]:
    """Summarize verified false positives & non-commercial rejections from live 9-species probe."""
    probe_path = pm.datasets_dir / "raw_metadata" / "phase3d2_probe_9species.json"
    evidence: list[dict[str, str]] = []
    if probe_path.exists():
        data = json.loads(probe_path.read_text(encoding="utf-8"))
        for sp, info in data.items():
            cat = info.get("category", "")
            for name_used, hits in (info.get("hits") or {}).items():
                if "inat_sounds" in hits:
                    for item in hits["inat_sounds"].get("exact_sample", []):
                        oid, qg, taxon, snds = item
                        lic = snds[0][0] if snds else ""
                        url = snds[0][1] if snds else ""
                        evidence.append(
                            {
                                "candidate_id": f"probe_inat_{oid}",
                                "group": "priority9_search_evidence",
                                "scientific_name": sp,
                                "animal_category": cat,
                                "dataset_source": "iNaturalist_Sound",
                                "source_recording_id": str(oid),
                                "audio_url": str(url),
                                "licence_normalized": str(lic),
                                "eligibility": "excluded_disallowed_licence",
                                "reason": f"Only available recording for {sp} (name={name_used}, quality={qg}) is {lic} (non-commercial).",
                            }
                        )
                if "wikimedia" in hits:
                    for pid, title, lic, url in hits["wikimedia"]:
                        evidence.append(
                            {
                                "candidate_id": f"probe_wm_{pid}",
                                "group": "priority9_search_evidence",
                                "scientific_name": sp,
                                "animal_category": cat,
                                "dataset_source": "Wikimedia_Commons",
                                "source_recording_id": str(pid),
                                "audio_url": str(url),
                                "licence_normalized": str(lic),
                                "eligibility": "excluded_non_biological",
                                "reason": f"Spoken language pronunciation ({title}), not a biological vocalisation.",
                            }
                        )
                if "zenodo_audio" in hits:
                    for zid, zlic, ztitle, _ in hits["zenodo_audio"]:
                        evidence.append(
                            {
                                "candidate_id": f"probe_zenodo_{zid}_{sp.replace(' ', '_')}",
                                "group": "priority9_search_evidence",
                                "scientific_name": sp,
                                "animal_category": cat,
                                "dataset_source": "Zenodo",
                                "source_recording_id": str(zid),
                                "audio_url": f"https://zenodo.org/records/{zid}",
                                "licence_normalized": str(zlic),
                                "eligibility": "excluded_unrelated_species",
                                "reason": f"Keyword match on unrelated species dataset: {ztitle} (great tit, zitting cisticola, king rat snake).",
                            }
                        )
    return evidence


def run_phase3d2(
    root_dir: str | Path | None = None,
    delay_seconds: float = 2.0,
    max_retries_per_file: int = 2,
    vlc_exe: Path | None = None,
) -> dict[str, Any]:
    """Execute cautious single-worker TSA retry, MP3 conversion, and 18-species coverage audit."""
    pm = PathManager.from_root(root_dir)
    pm.ensure_core_dirs()
    encoder = vlc_exe or find_vlc_executable()
    if encoder is None:
        raise RuntimeError("VLC executable not found; refusing to install unapproved tools.")

    audio_root = pm.datasets_dir / "audio"
    mp3_root = audio_root / "mp3"
    tmp_dir = pm.datasets_dir / "tmp_3d2"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load existing 106 validated MP3 records (never overwritten!).
    old_mp3_man = pm.metadata_dir / "phase3d_mp3_conversion_manifest.csv"
    manifest_rows: list[dict[str, str]] = []
    seen_orig_sha: dict[str, str] = {}
    seen_mp3_sha: dict[str, str] = {}
    existing_ids: set[str] = set()
    with old_mp3_man.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("conversion_status") not in {"copied_valid_mp3", "converted_valid_mp3"}:
                continue
            cid = r["candidate_id"]
            existing_ids.add(cid)
            if r.get("original_sha256"):
                seen_orig_sha[r["original_sha256"]] = cid
            if r.get("output_sha256"):
                seen_mp3_sha[r["output_sha256"]] = cid
            manifest_rows.append(
                {
                    "candidate_id": cid,
                    "origin": "existing_phase3d1",
                    "species_id": r["species_folder_name"].lower(),
                    "animal_category": r["animal_category"],
                    "species_folder_name": r["species_folder_name"],
                    "scientific_name": r["scientific_name"],
                    "common_name": r["common_name"],
                    "dataset_source": r["original_source"],
                    "source_recording_id": r["source_recording_id"],
                    "original_recording_url": r["original_recording_url"],
                    "audio_url": "",
                    "licence_normalized": r["licence_normalized"],
                    "licence_raw": r["licence_raw"],
                    "author": r["author"],
                    "attribution": r["attribution"],
                    "original_format": r["original_detected_format"],
                    "original_relative_path": r["original_relative_path"],
                    "original_file_size_bytes": r["original_file_size_bytes"],
                    "original_sha256": r["original_sha256"],
                    "original_duration_seconds": r["original_duration_seconds"],
                    "mp3_relative_path": r["output_relative_path"],
                    "mp3_file_size_bytes": r["output_file_size_bytes"],
                    "mp3_sha256": r["output_sha256"],
                    "mp3_duration_seconds": r["output_duration_seconds"],
                    "mp3_frame_count": r["mp3_frame_count"],
                    "mp3_decode_verified": r["decode_verified"],
                    "status": "existing_preserved",
                    "http_status": "",
                    "error_or_reason": "",
                    "updated_at_utc": r.get("processed_at_utc", ""),
                }
            )

    # 2. Select ONLY the 40 approved TSA ConnectionError records (+ document 7 excluded >40MB).
    retry_list, over_40mb_list = select_tsa_retry_records(pm)
    evidence_rows = _build_priority9_evidence(pm)

    candidate_rows: list[dict[str, str]] = []
    for r in retry_list:
        candidate_rows.append(
            {
                "candidate_id": r["candidate_id"],
                "group": "tsa_retry_40",
                "scientific_name": r["scientific_name"],
                "animal_category": r.get("biological_category", ""),
                "dataset_source": r["dataset_source"],
                "source_recording_id": r.get("recording_or_obs_id", ""),
                "audio_url": r.get("audio_url", ""),
                "licence_normalized": r.get("licence_normalized", ""),
                "eligibility": "eligible_retry",
                "reason": "Phase 3C approved TSA ConnectionError retry (CC BY-SA 3.0 DE verified)",
            }
        )
    for r in over_40mb_list:
        candidate_rows.append(
            {
                "candidate_id": r["candidate_id"],
                "group": "tsa_excluded_over_40mb",
                "scientific_name": r["scientific_name"],
                "animal_category": r.get("biological_category", ""),
                "dataset_source": r["dataset_source"],
                "source_recording_id": r.get("recording_or_obs_id", ""),
                "audio_url": r.get("audio_url", ""),
                "licence_normalized": r.get("licence_normalized", ""),
                "eligibility": "excluded_over_40mb",
                "reason": "Excluded per rule: exceeds 40 MB per-file cap; NOT retried.",
            }
        )
    candidate_rows.extend(evidence_rows)

    # 3. Single-worker cautious retry with gentle delay between requests.
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    retry_outcomes = Counter()

    for idx, rec in enumerate(retry_list, 1):
        cid = rec["candidate_id"]
        if cid in existing_ids:
            continue
        sci = strip_author_citation(rec["scientific_name"])
        sp_id = rec.get("species_id") or sci.lower().replace(" ", "_")
        sp_folder = sci.replace(" ", "_")
        cat = rec.get("biological_category", "")
        safe_cid = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in cid)
        url = rec.get("audio_url", "")

        out_row: dict[str, str] = {
            "candidate_id": cid,
            "origin": "new_phase3d2_tsa_retry",
            "species_id": sp_id,
            "animal_category": cat,
            "species_folder_name": sp_folder,
            "scientific_name": sci,
            "common_name": rec.get("common_name", ""),
            "dataset_source": rec["dataset_source"],
            "source_recording_id": rec.get("recording_or_obs_id", ""),
            "original_recording_url": rec.get("original_observation_url", ""),
            "audio_url": url,
            "licence_normalized": rec.get("licence_normalized", ""),
            "licence_raw": rec.get("licence_raw", ""),
            "author": rec.get("author", ""),
            "attribution": rec.get("attribution", ""),
            "original_format": "",
            "original_relative_path": "",
            "original_file_size_bytes": "",
            "original_sha256": "",
            "original_duration_seconds": "",
            "mp3_relative_path": "",
            "mp3_file_size_bytes": "",
            "mp3_sha256": "",
            "mp3_duration_seconds": "",
            "mp3_frame_count": "",
            "mp3_decode_verified": "no",
            "status": "failed_download",
            "http_status": "",
            "error_or_reason": "",
            "updated_at_utc": _utc_now_iso(),
        }

        if rec.get("licence_normalized") not in APPROVED_LICENCES:
            out_row["status"] = "excluded"
            out_row["error_or_reason"] = f"disallowed_licence:{rec.get('licence_normalized')}"
            manifest_rows.append(out_row)
            retry_outcomes["excluded"] += 1
            continue

        if idx > 1 and delay_seconds > 0:
            time.sleep(delay_seconds)

        part_path = tmp_dir / f"{safe_cid}.part"
        ok_dl, http_code, err_msg = _download_audio_file(
            session,
            url,
            part_path,
            timeout=(20.0, 90.0),
            max_file_bytes=MAX_TSA_FILE_BYTES,
            max_retries=max_retries_per_file,
        )
        out_row["http_status"] = http_code
        if not ok_dl:
            part_path.unlink(missing_ok=True)
            out_row["status"] = "failed_download"
            out_row["error_or_reason"] = err_msg
            manifest_rows.append(out_row)
            retry_outcomes["failed_download"] += 1
            logger.info("TSA retry %d/%d FAILED %s (%s): %s", idx, len(retry_list), cid, sci, err_msg)
            continue

        ok_aud, det_fmt, src_dur, _dur_src, notes = detect_audio_format_and_duration(part_path)
        orig_sha = compute_sha256(part_path)
        orig_size = part_path.stat().st_size
        out_row["original_format"] = det_fmt
        out_row["original_sha256"] = orig_sha
        out_row["original_file_size_bytes"] = str(orig_size)
        out_row["original_duration_seconds"] = "" if src_dur is None else str(src_dur)

        if not ok_aud:
            part_path.unlink(missing_ok=True)
            out_row["status"] = "invalid_audio"
            out_row["error_or_reason"] = notes
            manifest_rows.append(out_row)
            retry_outcomes["invalid_audio"] += 1
            continue

        if orig_sha in seen_orig_sha:
            part_path.unlink(missing_ok=True)
            out_row["status"] = "skipped_duplicate"
            out_row["error_or_reason"] = f"exact_sha256_duplicate_of:{seen_orig_sha[orig_sha]}"
            manifest_rows.append(out_row)
            retry_outcomes["skipped_duplicate"] += 1
            continue

        # Convert to separate MP3 BEFORE finalizing.
        tmp_mp3 = tmp_dir / f"{safe_cid}.tmp.mp3"
        ok_conv, conv_err = _vlc_convert_to_mp3(
            encoder, part_path, tmp_mp3, bitrate_kbps=ENCODING_BITRATE_KBPS, sample_rate=ENCODING_SAMPLE_RATE
        )
        if not ok_conv:
            part_path.unlink(missing_ok=True)
            tmp_mp3.unlink(missing_ok=True)
            out_row["status"] = "failed_mp3_conversion"
            out_row["error_or_reason"] = conv_err
            manifest_rows.append(out_row)
            retry_outcomes["failed_mp3_conversion"] += 1
            continue

        mp3_info = parse_mp3_frames(tmp_mp3)
        ok_dec, dec_err = _vlc_verify_decodable(encoder, tmp_mp3, tmp_dir / f"{safe_cid}.chk.wav")
        if not mp3_info["is_valid_mp3"] or not ok_dec:
            part_path.unlink(missing_ok=True)
            tmp_mp3.unlink(missing_ok=True)
            out_row["status"] = "failed_mp3_conversion"
            out_row["error_or_reason"] = dec_err if not ok_dec else mp3_info["reason"]
            manifest_rows.append(out_row)
            retry_outcomes["failed_mp3_conversion"] += 1
            continue

        mp3_sha = compute_sha256(tmp_mp3)
        if mp3_sha in seen_mp3_sha:
            part_path.unlink(missing_ok=True)
            tmp_mp3.unlink(missing_ok=True)
            out_row["status"] = "skipped_duplicate"
            out_row["error_or_reason"] = f"mp3_sha256_duplicate_of:{seen_mp3_sha[mp3_sha]}"
            manifest_rows.append(out_row)
            retry_outcomes["skipped_duplicate"] += 1
            continue

        # Save original in datasets/audio/<category>/<species_id>/ and MP3 in datasets/audio/mp3/<category>/<Genus_species>/.
        ext = _FORMAT_TO_EXT.get(det_fmt, ".wav")
        orig_dir = pm.ensure_within_root(audio_root / cat / sp_id)
        orig_dir.mkdir(parents=True, exist_ok=True)
        final_orig = pm.ensure_within_root(orig_dir / f"{safe_cid}{ext}")

        mp3_dir = pm.ensure_within_root(mp3_root / cat / sp_folder)
        mp3_dir.mkdir(parents=True, exist_ok=True)
        final_mp3 = pm.ensure_within_root(mp3_dir / f"{safe_cid}.mp3")

        shutil.move(str(part_path), str(final_orig))
        shutil.move(str(tmp_mp3), str(final_mp3))
        seen_orig_sha[orig_sha] = cid
        seen_mp3_sha[mp3_sha] = cid

        out_row["original_relative_path"] = pm.relative_posix(final_orig)
        out_row["mp3_relative_path"] = pm.relative_posix(final_mp3)
        out_row["mp3_file_size_bytes"] = str(final_mp3.stat().st_size)
        out_row["mp3_sha256"] = mp3_sha
        out_row["mp3_duration_seconds"] = str(mp3_info["duration_seconds"])
        out_row["mp3_frame_count"] = str(mp3_info["frames"])
        out_row["mp3_decode_verified"] = "yes"
        out_row["status"] = "recovered_and_converted_mp3"
        out_row["updated_at_utc"] = _utc_now_iso()
        manifest_rows.append(out_row)
        retry_outcomes["recovered_and_converted_mp3"] += 1
        logger.info("TSA retry %d/%d RECOVERED %s (%s) -> %.1fs MP3", idx, len(retry_list), cid, sci, mp3_info["duration_seconds"])

    if tmp_dir.exists() and not any(tmp_dir.iterdir()):
        tmp_dir.rmdir()

    # Write all 7 required outputs.
    cand_csv = pm.metadata_dir / "phase3d2_audio_candidates.csv"
    with cand_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CANDIDATE_HEADERS)
        w.writeheader()
        w.writerows(candidate_rows)

    man_csv = pm.metadata_dir / "phase3d2_audio_manifest.csv"
    with man_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_HEADERS)
        w.writeheader()
        w.writerows(manifest_rows)

    excl_csv = pm.reports_dir / "phase3d2_audio_exclusions.csv"
    with excl_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CANDIDATE_HEADERS)
        w.writeheader()
        for r in candidate_rows:
            if r["eligibility"] != "eligible_retry":
                w.writerow(r)

    fail_csv = pm.reports_dir / "phase3d2_audio_failures.csv"
    with fail_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FAILURE_HEADERS)
        w.writeheader()
        for r in manifest_rows:
            if r["status"] not in {"existing_preserved", "recovered_and_converted_mp3"}:
                w.writerow(
                    {
                        "candidate_id": r["candidate_id"],
                        "scientific_name": r["scientific_name"],
                        "animal_category": r["animal_category"],
                        "dataset_source": r["dataset_source"],
                        "audio_url": r["audio_url"],
                        "status": r["status"],
                        "http_status": r["http_status"],
                        "error_or_reason": r["error_or_reason"],
                        "logged_at_utc": r["updated_at_utc"],
                    }
                )

    valid_rows = [r for r in manifest_rows if r["status"] in {"existing_preserved", "recovered_and_converted_mp3"}]
    new_valid = [r for r in valid_rows if r["status"] == "recovered_and_converted_mp3"]

    uncovered_notes = {
        "Jamides celeno": "No biological audio in iNat/GBIF/audioBlast/Wikimedia/Zenodo/Dryad (non-vocal Lepidoptera butterfly).",
        "Leptosia nina": "No biological audio in iNat/GBIF/audioBlast/Wikimedia/Zenodo/Dryad (non-vocal Lepidoptera butterfly).",
        "Neptis hylas": "No biological audio in iNat/GBIF/audioBlast/Wikimedia/Zenodo/Dryad (non-vocal Lepidoptera butterfly).",
        "Oreochromis niloticus": "Only 1 iNat/GBIF sound exists (obs 229667253), excluded as CC-BY-NC 4.0.",
        "Ocypode ceratophthalmus": "No open-licence biological audio found across checked repos & verified synonyms.",
        "Etroplus suratensis": "No open-licence biological audio found across checked repos & verified synonyms.",
        "Calotes versicolor": "Only Wikimedia hit was French spoken pronunciation (File:Fr-Calotes versicolor.ogg), rejected.",
        "Calotes calotes": "No open-licence biological audio found across checked repos & verified synonyms.",
        "Varanus bengalensis": "No open-licence biological audio found across checked repos & verified synonyms.",
    }

    cov_rows: list[dict[str, str]] = []
    still_uncovered: list[str] = []
    for sp in ANIMAL_SHORTLIST:
        sci = strip_author_citation(sp["scientific_name"])
        sp_folder = sci.replace(" ", "_")
        sp_val = [r for r in valid_rows if r["scientific_name"] == sci]
        sp_old = sum(1 for r in sp_val if r["status"] == "existing_preserved")
        sp_new = sum(1 for r in sp_val if r["status"] == "recovered_and_converted_mp3")
        sp_bytes = sum(int(r["mp3_file_size_bytes"]) for r in sp_val if r["mp3_file_size_bytes"].isdigit())
        sp_dur = sum(float(r["mp3_duration_seconds"]) for r in sp_val if r["mp3_duration_seconds"])
        if not sp_val:
            still_uncovered.append(sci)
        cov_rows.append(
            {
                "animal_category": sp["category"],
                "species_folder_name": sp_folder,
                "scientific_name": sci,
                "common_name": sp["common_name"],
                "existing_mp3": str(sp_old),
                "new_3d2_mp3": str(sp_new),
                "total_valid_mp3": str(len(sp_val)),
                "total_original_recordings": str(len(sp_val)),
                "has_mp3_coverage": "yes" if sp_val else "no",
                "total_mp3_mb": f"{sp_bytes / (1024 * 1024):.2f}",
                "total_duration_minutes": f"{sp_dur / 60.0:.2f}",
                "coverage_note": uncovered_notes.get(sci, "covered") if not sp_val else "covered",
            }
        )

    cov_csv = pm.metadata_dir / "phase3d2_species_mp3_coverage.csv"
    with cov_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COVERAGE_HEADERS)
        w.writeheader()
        w.writerows(cov_rows)

    total_mp3_bytes = sum(int(r["mp3_file_size_bytes"]) for r in valid_rows if r["mp3_file_size_bytes"].isdigit())
    total_orig_bytes = sum(int(r["original_file_size_bytes"]) for r in valid_rows if r["original_file_size_bytes"].isdigit())
    total_dur_sec = sum(float(r["mp3_duration_seconds"]) for r in valid_rows if r["mp3_duration_seconds"])

    report: dict[str, Any] = {
        "schema_version": "3d2.audio.1",
        "generated_at_utc": _utc_now_iso(),
        "xeno_canto_api_used": False,
        "existing_mp3_preserved": len(existing_ids),
        "tsa_retry_attempted": len(retry_list),
        "tsa_over_40mb_not_retried": len(over_40mb_list),
        "tsa_retry_outcomes": dict(retry_outcomes),
        "new_valid_recovered_and_converted": len(new_valid),
        "total_valid_mp3": len(valid_rows),
        "unique_mp3_sha256": len({r["mp3_sha256"] for r in valid_rows}),
        "unique_original_sha256": len({r["original_sha256"] for r in valid_rows}),
        "species_with_mp3": len(ANIMAL_SHORTLIST) - len(still_uncovered),
        "species_without_mp3": len(still_uncovered),
        "still_uncovered_species": still_uncovered,
        "source_distribution_valid": dict(Counter(r["dataset_source"] for r in valid_rows)),
        "licence_distribution_valid": dict(Counter(r["licence_normalized"] for r in valid_rows)),
        "original_format_distribution_valid": dict(Counter(r["original_format"] for r in valid_rows)),
        "total_original_animal_mb": round(total_orig_bytes / (1024 * 1024), 2),
        "total_mp3_mb": round(total_mp3_bytes / (1024 * 1024), 2),
        "total_mp3_duration_minutes": round(total_dur_sec / 60.0, 2),
        "decode_verified_count": sum(1 for r in valid_rows if r["mp3_decode_verified"] == "yes"),
        "policy_audit": {
            "disallowed_licences": sum(1 for r in valid_rows if r["licence_normalized"] not in APPROVED_LICENCES),
            "missing_required_attribution": sum(
                1 for r in valid_rows if r["licence_normalized"] in {"CC-BY", "CC-BY-SA"} and not r["attribution"].strip()
            ),
        },
        "species_coverage": cov_rows,
    }

    json_path = pm.reports_dir / "phase3d2_audio_expansion_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Phase 3D-2 – Complete MP3 Audio Coverage Report",
        "",
        f"Generated: `{report['generated_at_utc']}`",
        "",
        "## Summary",
        "",
        f"- **Existing Phase 3D-1 MP3s preserved untouched:** {report['existing_mp3_preserved']}",
        f"- **TSA `ConnectionError` retry attempted (single-worker, 2s delay):** {report['tsa_retry_attempted']}",
        f"- **TSA >40 MB strictly NOT retried:** {report['tsa_over_40mb_not_retried']}",
        f"- **TSA retry outcomes:** `{report['tsa_retry_outcomes']}`",
        f"- **New recordings recovered & converted to validated MP3:** **+{report['new_valid_recovered_and_converted']}**",
        f"- **Total validated MP3 files:** **{report['total_valid_mp3']}** (`unique MP3 SHA-256: {report['unique_mp3_sha256']}`, `decode_verified: {report['decode_verified_count']}/{report['total_valid_mp3']}`)",
        f"- **Total original animal audio storage:** {report['total_original_animal_mb']:.2f} MB",
        f"- **Total MP3 storage:** {report['total_mp3_mb']:.2f} MB",
        f"- **Total MP3 duration:** {report['total_mp3_duration_minutes']:.2f} minutes",
        f"- **Species with MP3 coverage:** **{report['species_with_mp3']} / 18**",
        f"- **Species still without MP3 coverage:** **{report['species_without_mp3']} / 18**",
        f"- **Xeno-canto API used:** **No**",
        f"- **Sources (valid):** `{report['source_distribution_valid']}`",
        f"- **Licences (valid):** `{report['licence_distribution_valid']}`",
        "",
        "## Final 18-Species MP3 Coverage Table",
        "",
        "| Category | Scientific Name | Existing MP3 | New 3D-2 | Total MP3 | Covered | Duration (min) | MP3 MB | Note |",
        "|---|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for c in cov_rows:
        lines.append(
            f"| {c['animal_category']} | *{c['scientific_name']}* | {c['existing_mp3']} | "
            f"{c['new_3d2_mp3']} | **{c['total_valid_mp3']}** | {c['has_mp3_coverage']} | "
            f"{c['total_duration_minutes']} | {c['total_mp3_mb']} | {c['coverage_note']} |"
        )
    lines.extend(["", "STOP — awaiting instructions before preprocessing, splitting, training, or UI development."])
    md_path = pm.reports_dir / "phase3d2_audio_expansion_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_phase3d2()
    print(
        f"Phase 3D-2 complete: tsa_retried={rep['tsa_retry_attempted']}, "
        f"recovered_mp3={rep['new_valid_recovered_and_converted']}, "
        f"total_valid_mp3={rep['total_valid_mp3']}, "
        f"species_covered={rep['species_with_mp3']}/18, "
        f"mp3_mb={rep['total_mp3_mb']:.2f}, "
        f"total_min={rep['total_mp3_duration_minutes']:.2f}"
    )
