"""Phase 3 – Part A: Legally usable biodiversity audio discovery, download, and validation.

Reuses existing Phase 1-3 components without modifying image manifests or files:
- DEFAULT_SHORTLIST (22 approved species, unchanged)
- normalize_licence / APPROVED_LICENCES (CC0, CC-BY, CC-BY-SA only)
- recover_gbif_attribution / evaluate_attribution_policy
- validate_taxonomy, make_species_id, strip_author_citation
- classify_geography, format_geography_tags, compute_sha256, PathManager

Supported audio sources:
- iNaturalist API v1 sound observations (no key required)
- GBIF Occurrence API v1 mediaType=Sound (no key required)
- Xeno-canto API (checked gracefully; API v3 requires XC_API_KEY env var)
- Macaulay Library: documented as excluded (copyrighted; no bulk download permission)
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import struct
import time
import wave
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from src.dataset.acquisition_preview import (
    APPROVED_LICENCES,
    DEFAULT_SHORTLIST,
    WESTERN_GHATS_LAT_MAX,
    WESTERN_GHATS_LAT_MIN,
    WESTERN_GHATS_LON_MAX,
    WESTERN_GHATS_LON_MIN,
    WESTERN_GHATS_WKT,
    evaluate_attribution_policy,
    normalize_licence,
    recover_gbif_attribution,
)
from src.dataset.dataset_discovery import (
    MetadataClient,
    classify_geography,
    format_geography_tags,
)
from src.dataset.taxonomy_mapper import make_species_id, strip_author_citation, validate_taxonomy
from src.preprocessing.image_validator import compute_sha256
from src.utils.logging_config import get_logger
from src.utils.path_manager import PathManager

logger = get_logger("dataset.audio_acquisition")

USER_AGENT = (
    "HACKHERE-BeyondTheCanopy/0.4 (OOTY HACKS 2026 biodiversity audio acquisition; "
    "CC0/CC-BY/CC-BY-SA only, rate-limited)"
)

AUDIO_MANIFEST_HEADERS: list[str] = [
    "candidate_id",
    "species_id",
    "kingdom",
    "biological_category",
    "scientific_name",
    "common_name",
    "dataset_source",
    "recording_or_obs_id",
    "external_inat_obs_id",
    "original_observation_url",
    "audio_url",
    "licence_raw",
    "licence_normalized",
    "licence_status",
    "author",
    "attribution",
    "attribution_status",
    "reported_format",
    "detected_format",
    "duration_seconds",
    "duration_source",
    "file_size_bytes",
    "sha256",
    "geographical_coverage",
    "latitude",
    "longitude",
    "recording_date",
    "description",
    "biological_observation_check",
    "download_status",  # "downloaded_valid" | "skipped_existing_valid" | "skipped_duplicate" | "excluded" | "failed" | "invalid_audio"
    "exclusion_or_error_reason",
    "http_status",
    "local_relative_path",
    "updated_at_utc",
]

AUDIO_FAILED_HEADERS: list[str] = [
    "candidate_id",
    "species_id",
    "scientific_name",
    "dataset_source",
    "recording_or_obs_id",
    "audio_url",
    "download_status",
    "licence_normalized",
    "http_status",
    "reason",
    "logged_at_utc",
]

_FORMAT_TO_EXT: dict[str, str] = {
    "WAV": ".wav",
    "MP3": ".mp3",
    "M4A": ".m4a",
    "OGG": ".ogg",
    "FLAC": ".flac",
    "WEBM": ".webm",
    "AAC": ".aac",
}

_INAT_OBS_RE = re.compile(r"inaturalist\.org/observations/(\d+)", re.IGNORECASE)
_ENV_ONLY_RE = re.compile(
    r"\b(background\s+only|ambient\s+only|environmental\s+only|no\s+target\s+species|rain\s+only|wind\s+only|soundscape\s+only)\b",
    re.IGNORECASE,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _extract_inat_obs_id(*values: str | None) -> str:
    for val in values:
        if not val:
            continue
        m = _INAT_OBS_RE.search(str(val))
        if m:
            return m.group(1)
    return ""


def _parse_inat_location(loc: str | None) -> tuple[float | None, float | None]:
    if not loc or "," not in loc:
        return None, None
    parts = loc.split(",", 1)
    try:
        return float(parts[0].strip()), float(parts[1].strip())
    except ValueError:
        return None, None


def _parse_wav_riff_header(file_path: Path) -> tuple[bool, float | None, str]:
    """Pure-stdlib RIFF/WAVE parser supporting PCM (1), IEEE float (3), and EXTENSIBLE (0xFFFE)."""
    try:
        with file_path.open("rb") as fh:
            riff_hdr = fh.read(12)
            if len(riff_hdr) < 12 or riff_hdr[:4] != b"RIFF" or riff_hdr[8:12] != b"WAVE":
                return False, None, "invalid_riff_wave_header"

            audio_format: int | None = None
            channels: int | None = None
            sample_rate: int | None = None
            byte_rate: int | None = None
            bits_per_sample: int | None = None
            data_size: int | None = None

            file_size = file_path.stat().st_size
            while fh.tell() + 8 <= file_size:
                chunk_hdr = fh.read(8)
                if len(chunk_hdr) < 8:
                    break
                chunk_id = chunk_hdr[:4]
                chunk_size = struct.unpack("<I", chunk_hdr[4:8])[0]
                start_pos = fh.tell()
                next_pos = start_pos + chunk_size + (chunk_size & 1)

                if chunk_id == b"fmt " and chunk_size >= 16:
                    fmt_bytes = fh.read(min(chunk_size, 40))
                    audio_format, channels, sample_rate, byte_rate, _block_align, bits_per_sample = struct.unpack(
                        "<HHIIHH", fmt_bytes[:16]
                    )
                    if audio_format == 0xFFFE and len(fmt_bytes) >= 26:
                        sub_code = struct.unpack("<H", fmt_bytes[24:26])[0]
                        if sub_code in (1, 3):
                            audio_format = sub_code
                elif chunk_id == b"data":
                    data_size = chunk_size

                if next_pos < start_pos or next_pos > file_size + 1:
                    break
                fh.seek(next_pos)

            if audio_format not in (1, 3, 0xFFFE):
                return False, None, f"unsupported_wav_format:{audio_format}"
            if not sample_rate or not byte_rate or byte_rate <= 0:
                return False, None, "invalid_wav_fmt_rates"
            dur = round(data_size / float(byte_rate), 3) if data_size is not None and data_size > 0 else None
            fmt_label = {1: "PCM", 3: "IEEE_FLOAT", 0xFFFE: "EXTENSIBLE"}.get(audio_format, str(audio_format))
            return True, dur, f"wav={fmt_label};channels={channels};rate={sample_rate};bits={bits_per_sample}"
    except (OSError, struct.error) as exc:
        return False, None, f"corrupt_wav:{exc}"


def _parse_flac_duration(file_path: Path) -> float | None:
    """Read exact FLAC duration from STREAMINFO metadata block via stdlib struct."""
    try:
        with file_path.open("rb") as fh:
            if fh.read(4) != b"fLaC":
                return None
            blk_hdr = fh.read(4)
            if len(blk_hdr) < 4 or (blk_hdr[0] & 0x7F) != 0:
                return None
            blk_len = int.from_bytes(blk_hdr[1:4], "big")
            if blk_len < 34:
                return None
            streaminfo = fh.read(34)
            if len(streaminfo) < 18:
                return None
            # Bytes 10..17 hold: 20-bit sample_rate | 3-bit channels-1 | 5-bit bps-1 | 36-bit total_samples
            packed = int.from_bytes(streaminfo[10:18], "big")
            sample_rate = (packed >> 44) & 0xFFFFF
            total_samples = packed & ((1 << 36) - 1)
            if sample_rate > 0 and total_samples > 0:
                return round(total_samples / float(sample_rate), 3)
    except (OSError, ValueError):
        return None
    return None


def _parse_mp4_mvhd_duration(file_path: Path) -> float | None:
    """Read exact duration from MP4/M4A ``mvhd`` box via stdlib struct."""
    try:
        file_size = file_path.stat().st_size
        with file_path.open("rb") as fh:
            def _walk(end_pos: int, depth: int = 0) -> float | None:
                if depth > 4:
                    return None
                while fh.tell() + 8 <= end_pos:
                    hdr = fh.read(8)
                    if len(hdr) < 8:
                        return None
                    size, btype = struct.unpack(">I4s", hdr)
                    hdr_len = 8
                    if size == 1:
                        ext = fh.read(8)
                        if len(ext) < 8:
                            return None
                        size = struct.unpack(">Q", ext)[0]
                        hdr_len = 16
                    elif size == 0:
                        size = end_pos - (fh.tell() - 8)
                    if size < hdr_len:
                        return None
                    box_end = fh.tell() - hdr_len + size
                    if btype == b"moov":
                        res = _walk(min(box_end, end_pos), depth + 1)
                        if res is not None:
                            return res
                    elif btype == b"mvhd":
                        payload = fh.read(min(32, max(0, box_end - fh.tell())))
                        if len(payload) >= 20 and payload[0] == 0:
                            timescale, duration = struct.unpack(">II", payload[12:20])
                            if timescale > 0 and duration > 0:
                                return round(duration / float(timescale), 3)
                        elif len(payload) >= 32 and payload[0] == 1:
                            timescale, duration = struct.unpack(">IQ", payload[20:32])
                            if timescale > 0 and duration > 0:
                                return round(duration / float(timescale), 3)
                    fh.seek(min(box_end, end_pos))
                return None

            return _walk(file_size)
    except (OSError, struct.error):
        return None


def detect_audio_format_and_duration(file_path: Path) -> tuple[bool, str, float | None, str, str]:
    """Validate audio file magic bytes using stdlib only and extract duration where supported.

    Supports integer PCM WAV, IEEE float WAV (format 3), EXTENSIBLE WAV (0xFFFE),
    FLAC STREAMINFO duration, and M4A/MP4 mvhd duration without external binaries.
    """
    if not file_path.exists() or not file_path.is_file():
        return False, "", None, "unavailable", "file_missing"
    size = file_path.stat().st_size
    if size < 16:
        return False, "", None, "unavailable", f"file_too_small:{size}"

    with file_path.open("rb") as fh:
        header = fh.read(64)

    # Reject obvious HTML/JSON error bodies saved instead of audio.
    stripped = header.lstrip().lower()
    if stripped.startswith((b"<!doctype", b"<html", b"{", b"[", b"<?xml")):
        return False, "", None, "unavailable", "non_audio_text_payload"

    if header.startswith(b"RIFF") and header[8:12] == b"WAVE":
        try:
            with wave.open(str(file_path), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                if rate <= 0:
                    return False, "WAV", None, "unavailable", "invalid_wav_sample_rate"
                dur = round(frames / float(rate), 3)
                return True, "WAV", dur, "stdlib_wave", f"channels={wf.getnchannels()};rate={rate}"
        except (wave.Error, EOFError):
            ok_riff, dur_riff, notes_riff = _parse_wav_riff_header(file_path)
            if ok_riff:
                return True, "WAV", dur_riff, "stdlib_riff" if dur_riff is not None else "unavailable", notes_riff
            return False, "WAV", None, "unavailable", notes_riff

    if header.startswith(b"fLaC"):
        dur_flac = _parse_flac_duration(file_path)
        return True, "FLAC", dur_flac, "stdlib_flac_streaminfo" if dur_flac is not None else "unavailable", "ok_magic_flac"

    if header.startswith(b"OggS"):
        return True, "OGG", None, "unavailable_no_stdlib_decoder", "ok_magic_ogg"

    if len(header) >= 12 and header[4:8] == b"ftyp":
        brand = header[8:12].decode("ascii", errors="ignore").strip()
        dur_m4a = _parse_mp4_mvhd_duration(file_path)
        return (
            True,
            "M4A",
            dur_m4a,
            "stdlib_mp4_mvhd" if dur_m4a is not None else "unavailable",
            f"ok_magic_ftyp:{brand}",
        )

    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return True, "WEBM", None, "unavailable_no_stdlib_decoder", "ok_magic_ebml"

    # MP3: ID3v2 tag or MPEG frame sync (11 set bits: 0xFF 0xE0 mask).
    if header.startswith(b"ID3"):
        return True, "MP3", None, "unavailable_no_stdlib_decoder", "ok_magic_id3"
    if header[0] == 0xFF and (header[1] & 0xE0) == 0xE0:
        layer = (header[1] >> 1) & 0x03
        if layer == 0:
            return True, "AAC", None, "unavailable_no_stdlib_decoder", "ok_magic_adts_aac"
        return True, "MP3", None, "unavailable_no_stdlib_decoder", "ok_magic_mpeg_sync"

    return False, "", None, "unavailable", "unrecognized_audio_header"


def _is_valid_audio_url(url: str) -> tuple[bool, str]:
    cleaned = (url or "").strip()
    if not cleaned:
        return False, "missing_url"
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False, "invalid_url_scheme"
    path_lower = parsed.path.lower()
    if path_lower.endswith((".jpg", ".jpeg", ".png", ".webp", ".gif", ".pdf", ".html", ".htm", ".xml")):
        return False, "non_audio_extension"
    return True, "ok"


def _check_biological_observation(description: str, basis_of_record: str) -> str:
    if _ENV_ONLY_RE.search(description or ""):
        return "environmental_only"
    if basis_of_record.upper() == "PRESERVED_SPECIMEN":
        return "preserved_specimen"
    return "biological_observation"


def _parse_xc_duration(length_str: str | None) -> float | None:
    if not length_str or ":" not in length_str:
        return None
    parts = length_str.strip().split(":")
    try:
        if len(parts) == 2:
            return float(int(parts[0]) * 60 + float(parts[1]))
        if len(parts) == 3:
            return float(int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2]))
    except ValueError:
        return None
    return None


def _base_row(
    *,
    candidate_id: str,
    species: dict[str, str],
    dataset_source: str,
    recording_or_obs_id: str,
    external_inat_obs_id: str,
    original_observation_url: str,
    audio_url: str,
    licence_raw: str,
    author: str,
    attribution: str,
    attribution_status: str,
    reported_format: str,
    geographical_coverage: str,
    latitude: float | None,
    longitude: float | None,
    recording_date: str,
    description: str,
    bio_check: str,
    duration_seconds: float | None = None,
    duration_source: str = "unavailable",
) -> dict[str, str]:
    sci = strip_author_citation(species["scientific_name"])
    norm_lic, lic_status = normalize_licence(licence_raw)
    return {
        "candidate_id": candidate_id,
        "species_id": make_species_id(sci),
        "kingdom": species["kingdom"],
        "biological_category": species["category"],
        "scientific_name": sci,
        "common_name": species.get("common_name", ""),
        "dataset_source": dataset_source,
        "recording_or_obs_id": recording_or_obs_id,
        "external_inat_obs_id": external_inat_obs_id,
        "original_observation_url": original_observation_url,
        "audio_url": audio_url,
        "licence_raw": licence_raw,
        "licence_normalized": norm_lic,
        "licence_status": lic_status,
        "author": author,
        "attribution": attribution,
        "attribution_status": attribution_status,
        "reported_format": reported_format,
        "detected_format": "",
        "duration_seconds": "" if duration_seconds is None else str(duration_seconds),
        "duration_source": duration_source,
        "file_size_bytes": "",
        "sha256": "",
        "geographical_coverage": geographical_coverage,
        "latitude": "" if latitude is None else str(latitude),
        "longitude": "" if longitude is None else str(longitude),
        "recording_date": recording_date,
        "description": (description or "").replace("\r", " ").replace("\n", " ").strip()[:500],
        "biological_observation_check": bio_check,
        "download_status": "pending",
        "exclusion_or_error_reason": "",
        "http_status": "",
        "local_relative_path": "",
        "updated_at_utc": _utc_now_iso(),
    }


def discover_inat_sounds(
    client: MetadataClient,
    species: dict[str, str],
    max_per_species: int = 25,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Query iNaturalist API v1 for research-grade sound observations of one species."""
    sci = strip_author_citation(species["scientific_name"])
    sp_id = make_species_id(sci)
    base_url = "https://api.inaturalist.org/v1/observations"
    wg_box = {
        "swlat": WESTERN_GHATS_LAT_MIN,
        "swlng": WESTERN_GHATS_LON_MIN,
        "nelat": WESTERN_GHATS_LAT_MAX,
        "nelng": WESTERN_GHATS_LON_MAX,
    }
    stats: dict[str, Any] = {"inat_total_any_licence_global": 0, "inat_total_approved_global": 0, "errors": []}
    rows: list[dict[str, str]] = []
    seen_sounds: set[str] = set()

    # Count total available sounds (any licence) for honest reporting.
    try:
        cnt_data, _ = client.get_json(
            base_url,
            params={"taxon_name": sci, "sounds": "true", "quality_grade": "research", "per_page": 0},
            cache_name=f"phase3_audio/inat_{sp_id}_count_all.json",
        )
        stats["inat_total_any_licence_global"] = int(cnt_data.get("total_results", 0))
    except Exception as exc:
        stats["errors"].append(f"inat_count:{type(exc).__name__}: {exc}")

    # Prioritise Western Ghats -> Global for approved sound licences.
    for scope_name, extra in (("wg", wg_box), ("global", {})):
        if len([r for r in rows if r["licence_status"] == "approved"]) >= max_per_species:
            break
        try:
            data, _ = client.get_json(
                base_url,
                params={
                    "taxon_name": sci,
                    "sounds": "true",
                    "quality_grade": "research",
                    "sound_license": "cc0,cc-by,cc-by-sa",
                    "per_page": min(max_per_species * 2, 50),
                    "page": 1,
                    "order_by": "votes",
                    **extra,
                },
                cache_name=f"phase3_audio/inat_{sp_id}_{scope_name}.json",
            )
            if scope_name == "global":
                stats["inat_total_approved_global"] = int(data.get("total_results", 0))

            for obs in data.get("results", []):
                obs_id = str(obs.get("id") or "")
                taxon = obs.get("taxon") or {}
                taxon_name = strip_author_citation(str(taxon.get("name") or ""))
                if taxon_name.lower() != sci.lower():
                    continue
                lat, lon = _parse_inat_location(obs.get("location"))
                geo_tags = classify_geography(latitude=lat, longitude=lon)
                obs_uri = str(obs.get("uri") or f"https://www.inaturalist.org/observations/{obs_id}")
                user = obs.get("user") or {}
                author = str(user.get("name") or user.get("login") or "").strip()
                desc = str(obs.get("description") or "")
                rec_date = str(obs.get("observed_on") or "")

                for s in (obs.get("sounds") or [])[:1]:
                    sound_id = str(s.get("id") or "")
                    cid = f"inat_snd_{obs_id}_{sound_id}"
                    if cid in seen_sounds:
                        continue
                    seen_sounds.add(cid)

                    raw_lic = str(s.get("license_code") or "").strip()
                    norm_lic, _ = normalize_licence(raw_lic)
                    attrib = str(s.get("attribution") or "").strip()
                    attrib_src = "sound.attribution" if attrib else ""
                    if not attrib and author and norm_lic != "CC0":
                        attrib = author
                        attrib_src = "obs.user"
                    attrib_status = evaluate_attribution_policy(attrib, attrib_src, norm_lic)
                    file_url = str(s.get("file_url") or "").strip()
                    fmt = str(s.get("file_content_type") or "").strip()
                    bio_check = _check_biological_observation(desc, "HUMAN_OBSERVATION")

                    rows.append(
                        _base_row(
                            candidate_id=cid,
                            species={**species, "common_name": str(taxon.get("preferred_common_name") or species.get("common_name") or "")},
                            dataset_source="iNaturalist_Sound",
                            recording_or_obs_id=f"{obs_id}:{sound_id}",
                            external_inat_obs_id=obs_id,
                            original_observation_url=obs_uri,
                            audio_url=file_url,
                            licence_raw=raw_lic,
                            author=author,
                            attribution=attrib,
                            attribution_status=attrib_status,
                            reported_format=fmt,
                            geographical_coverage=format_geography_tags(geo_tags),
                            latitude=lat,
                            longitude=lon,
                            recording_date=rec_date,
                            description=desc,
                            bio_check=bio_check,
                        )
                    )
        except Exception as exc:
            stats["errors"].append(f"inat_{scope_name}:{type(exc).__name__}: {exc}")

    return rows, stats


def discover_gbif_sounds(
    client: MetadataClient,
    species: dict[str, str],
    max_per_species: int = 25,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Query GBIF Occurrence API v1 for Sound multimedia records of one species."""
    sci = strip_author_citation(species["scientific_name"])
    sp_id = make_species_id(sci)
    base_url = "https://api.gbif.org/v1/occurrence/search"
    stats: dict[str, Any] = {"gbif_total_any_licence_global": 0, "gbif_total_approved_global": 0, "errors": []}
    rows: list[dict[str, str]] = []
    seen_occ: set[str] = set()

    try:
        cnt_data, _ = client.get_json(
            base_url,
            params={"scientificName": sci, "mediaType": "Sound", "limit": 0},
            cache_name=f"phase3_audio/gbif_{sp_id}_count_all.json",
        )
        stats["gbif_total_any_licence_global"] = int(cnt_data.get("count", 0))
    except Exception as exc:
        stats["errors"].append(f"gbif_count:{type(exc).__name__}: {exc}")

    if stats["gbif_total_any_licence_global"] == 0:
        return rows, stats

    for scope_name, extra in (("wg", {"country": "IN", "geometry": WESTERN_GHATS_WKT}), ("global", {})):
        if len(rows) >= max_per_species:
            break
        cache_file = client.cache_dir / f"phase3_audio/gbif_{sp_id}_{scope_name}.json"
        try:
            if cache_file.exists():
                data = json.loads(cache_file.read_text(encoding="utf-8"))
            else:
                params: list[tuple[str, Any]] = [
                    ("scientificName", sci),
                    ("mediaType", "Sound"),
                    ("limit", min(max_per_species, 50)),
                    ("offset", 0),
                    ("license", "CC0_1_0"),
                    ("license", "CC_BY_4_0"),
                ]
                for k, v in extra.items():
                    params.append((k, v))
                client._throttle()
                resp = client.session.get(
                    base_url,
                    params=params,
                    headers={"User-Agent": client.user_agent, "Accept": "application/json"},
                    timeout=client.timeout_seconds,
                )
                resp.raise_for_status()
                data = resp.json()
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

            if scope_name == "global":
                stats["gbif_total_approved_global"] = int(data.get("count", 0))

            for occ in data.get("results", []):
                occ_key = str(occ.get("key") or occ.get("gbifID") or "")
                if not occ_key or occ_key in seen_occ:
                    continue
                seen_occ.add(occ_key)
                occ_lic = str(occ.get("license") or "")
                basis = str(occ.get("basisOfRecord") or "")
                inat_obs = _extract_inat_obs_id(occ.get("occurrenceID"), occ.get("references"))
                occ_url = str(occ.get("references") or f"https://www.gbif.org/occurrence/{occ_key}")
                lat = occ.get("decimalLatitude")
                lon = occ.get("decimalLongitude")
                geo_tags = classify_geography(str(occ.get("countryCode") or ""), lat, lon)
                rec_date = str(occ.get("eventDate") or "")
                desc = str(occ.get("occurrenceRemarks") or occ.get("behavior") or "")

                for idx, media in enumerate(occ.get("media") or []):
                    mtype = str(media.get("type") or "").strip().lower()
                    if mtype not in {"sound", "audio"}:
                        continue
                    url = str(media.get("identifier") or "").strip()
                    raw_lic = str(media.get("license") or occ_lic).strip()
                    norm_lic, _ = normalize_licence(raw_lic)
                    attrib, attrib_src, author = recover_gbif_attribution(occ, media)
                    attrib_status = evaluate_attribution_policy(attrib, attrib_src, norm_lic)
                    reported_fmt = str(media.get("format") or "").strip()
                    bio_check = _check_biological_observation(desc, basis)

                    rows.append(
                        _base_row(
                            candidate_id=f"gbif_snd_{occ_key}_{idx}",
                            species=species,
                            dataset_source="GBIF_Sound",
                            recording_or_obs_id=occ_key,
                            external_inat_obs_id=inat_obs,
                            original_observation_url=occ_url,
                            audio_url=url,
                            licence_raw=raw_lic,
                            author=author,
                            attribution=attrib,
                            attribution_status=attrib_status,
                            reported_format=reported_fmt,
                            geographical_coverage=format_geography_tags(geo_tags),
                            latitude=float(lat) if lat is not None else None,
                            longitude=float(lon) if lon is not None else None,
                            recording_date=rec_date,
                            description=desc or str(media.get("description") or ""),
                            bio_check=bio_check,
                        )
                    )
        except Exception as exc:
            stats["errors"].append(f"gbif_{scope_name}:{type(exc).__name__}: {exc}")

    return rows, stats


def probe_xeno_canto_status(client: MetadataClient) -> dict[str, Any]:
    """Check Xeno-canto API availability honestly without bypassing credentials.

    Uses XC_API_KEY env var for v3 ONLY if explicitly supplied by the user.
    """
    api_key = os.environ.get("XC_API_KEY", "").strip()
    if api_key:
        return {"status": "key_configured", "endpoint": "https://xeno-canto.org/api/3/recordings", "note": "XC_API_KEY present in environment."}

    # Check whether legacy v2 public endpoint is still open without bypassing anything.
    test_url = "https://xeno-canto.org/api/2/recordings"
    try:
        client._throttle()
        resp = client.session.get(
            test_url,
            params={"query": "Pavo cristatus", "page": 1},
            headers={"User-Agent": USER_AGENT},
            timeout=15,
        )
        if resp.status_code == 200:
            try:
                data = resp.json()
                if "recordings" in data:
                    return {
                        "status": "v2_open",
                        "endpoint": test_url,
                        "note": f"Legacy v2 responded HTTP 200 (numRecordings={data.get('numRecordings')}).",
                    }
            except ValueError:
                pass
        return {
            "status": "auth_required_or_unavailable",
            "endpoint": "https://xeno-canto.org/api/3/recordings",
            "http_status": resp.status_code,
            "note": (
                f"Xeno-canto v2 returned HTTP {resp.status_code}; API v3 requires a registered XC_API_KEY. "
                "Not bypassed."
            ),
        }
    except Exception as exc:
        return {
            "status": "unavailable",
            "endpoint": test_url,
            "note": f"Could not reach Xeno-canto: {type(exc).__name__}: {exc}",
        }


def _download_audio_file(
    session: requests.Session,
    url: str,
    part_path: Path,
    timeout: tuple[float, float] = (10.0, 30.0),
    max_file_bytes: int = 25 * 1024 * 1024,
    max_retries: int = 2,
) -> tuple[bool, str, str]:
    part_path.parent.mkdir(parents=True, exist_ok=True)
    last_code = ""
    last_err = ""
    for attempt in range(1, max_retries + 1):
        try:
            with session.get(url, stream=True, timeout=timeout, allow_redirects=True) as resp:
                last_code = str(resp.status_code)
                if resp.status_code >= 400:
                    last_err = f"HTTP {resp.status_code}"
                    if resp.status_code in {400, 401, 403, 404, 410}:
                        return False, last_code, last_err
                    if attempt < max_retries:
                        time.sleep(1.5 * attempt)
                        continue
                    return False, last_code, last_err

                ctype = (resp.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                if ctype.startswith(("text/html", "application/json", "image/", "text/plain")):
                    return False, last_code, f"non_audio_content_type:{ctype}"

                written = 0
                with part_path.open("wb") as out:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if not chunk:
                            continue
                        written += len(chunk)
                        if written > max_file_bytes:
                            out.close()
                            part_path.unlink(missing_ok=True)
                            return False, last_code, f"exceeded_max_bytes:{max_file_bytes}"
                        out.write(chunk)
                if written == 0:
                    part_path.unlink(missing_ok=True)
                    return False, last_code, "empty_response"
                return True, last_code, ""
        except requests.RequestException as exc:
            part_path.unlink(missing_ok=True)
            last_err = f"{type(exc).__name__}: {str(exc)[:200]}"
            if attempt < max_retries:
                time.sleep(1.5 * attempt)
    return False, last_code, last_err


def run_audio_acquisition(
    root_dir: str | Path | None = None,
    shortlist: list[dict[str, str]] | None = None,
    max_per_species: int = 10,
    max_total_mb: float = 400.0,
) -> dict[str, Any]:
    """Discover, validate, deduplicate, and download openly licensed audio recordings."""
    pm = PathManager.from_root(root_dir)
    pm.ensure_core_dirs()
    audio_root = pm.datasets_dir / "audio"
    audio_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = pm.datasets_dir / "tmp_audio"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    client = MetadataClient(cache_dir=pm.datasets_dir / "raw_metadata", min_delay_seconds=0.35, user_agent=USER_AGENT)
    target_species = shortlist or DEFAULT_SHORTLIST

    # Probe Xeno-canto status honestly (no credential bypassing).
    xc_status = probe_xeno_canto_status(client)

    all_rows: list[dict[str, str]] = []
    source_stats: dict[str, Any] = {}
    for sp in target_species:
        tax = validate_taxonomy(sp["scientific_name"], sp["kingdom"], sp["category"])
        if not tax.is_valid:
            continue
        inat_rows, inat_st = discover_inat_sounds(client, sp, max_per_species=max_per_species)
        gbif_rows, gbif_st = discover_gbif_sounds(client, sp, max_per_species=max_per_species)
        all_rows.extend(inat_rows)
        all_rows.extend(gbif_rows)
        source_stats[tax.scientific_name] = {**inat_st, **gbif_st}

    # Deduplicate by exact URL and cross-source iNaturalist observation ID (prefer direct iNat).
    all_rows.sort(key=lambda r: (0 if r["dataset_source"] == "iNaturalist_Sound" else 1, r["candidate_id"]))
    seen_urls: set[str] = set()
    seen_inat_obs: dict[str, str] = {}
    seen_sha256: dict[str, str] = {}
    downloaded_count_by_sp: Counter[str] = Counter()
    total_bytes_downloaded = 0
    max_total_bytes = int(max_total_mb * 1024 * 1024)

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    # Pre-check any existing files on disk for resumability.
    for row in all_rows:
        # Strict pre-download gates.
        if row["licence_status"] != "approved" or row["licence_normalized"] not in APPROVED_LICENCES:
            row["download_status"] = "excluded"
            row["exclusion_or_error_reason"] = f"licence_{row['licence_status']}:{row['licence_normalized']}"
            continue
        if row["licence_normalized"] in {"CC-BY", "CC-BY-SA"} and row["attribution_status"] == "missing_required":
            row["download_status"] = "excluded"
            row["exclusion_or_error_reason"] = "missing_required_attribution"
            continue
        if row["biological_observation_check"] != "biological_observation":
            row["download_status"] = "excluded"
            row["exclusion_or_error_reason"] = row["biological_observation_check"]
            continue

        ok_url, url_reason = _is_valid_audio_url(row["audio_url"])
        if not ok_url:
            row["download_status"] = "excluded"
            row["exclusion_or_error_reason"] = url_reason
            continue

        url_key = row["audio_url"].split("?", 1)[0].strip().lower()
        if url_key in seen_urls:
            row["download_status"] = "skipped_duplicate"
            row["exclusion_or_error_reason"] = "duplicate_url"
            continue
        inat_obs = row["external_inat_obs_id"]
        if inat_obs and inat_obs in seen_inat_obs and seen_inat_obs[inat_obs] != row["dataset_source"]:
            row["download_status"] = "skipped_duplicate"
            row["exclusion_or_error_reason"] = "duplicate_cross_source_obs"
            continue

        seen_urls.add(url_key)
        if inat_obs:
            seen_inat_obs[inat_obs] = row["dataset_source"]

        sp_id = row["species_id"]
        if downloaded_count_by_sp[sp_id] >= max_per_species:
            row["download_status"] = "excluded"
            row["exclusion_or_error_reason"] = "exceeds_species_cap"
            continue
        if total_bytes_downloaded >= max_total_bytes:
            row["download_status"] = "excluded"
            row["exclusion_or_error_reason"] = "exceeds_total_storage_cap"
            continue

        safe_cid = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in row["candidate_id"])
        sp_dir = pm.ensure_within_root(audio_root / row["biological_category"] / sp_id)
        existing_matches = list(sp_dir.glob(f"{safe_cid}.*")) if sp_dir.exists() else []
        if existing_matches:
            existing_file = existing_matches[0]
            ok_aud, det_fmt, dur, dur_src, notes = detect_audio_format_and_duration(existing_file)
            if ok_aud:
                digest = compute_sha256(existing_file)
                seen_sha256[digest] = row["candidate_id"]
                row["detected_format"] = det_fmt
                row["duration_seconds"] = "" if dur is None else str(dur)
                row["duration_source"] = dur_src
                row["file_size_bytes"] = str(existing_file.stat().st_size)
                row["sha256"] = digest
                row["local_relative_path"] = pm.relative_posix(existing_file)
                row["download_status"] = "skipped_existing_valid"
                row["updated_at_utc"] = _utc_now_iso()
                downloaded_count_by_sp[sp_id] += 1
                total_bytes_downloaded += existing_file.stat().st_size
                continue

        part_path = tmp_dir / f"{safe_cid}.part"
        ok_dl, http_code, err_msg = _download_audio_file(session, row["audio_url"], part_path)
        row["http_status"] = http_code
        row["updated_at_utc"] = _utc_now_iso()
        if not ok_dl:
            part_path.unlink(missing_ok=True)
            row["download_status"] = "failed"
            row["exclusion_or_error_reason"] = err_msg
            continue

        ok_aud, det_fmt, dur, dur_src, notes = detect_audio_format_and_duration(part_path)
        row["detected_format"] = det_fmt
        row["duration_seconds"] = "" if dur is None else str(dur)
        row["duration_source"] = dur_src
        row["file_size_bytes"] = str(part_path.stat().st_size)
        digest = compute_sha256(part_path)
        row["sha256"] = digest

        if not ok_aud:
            part_path.unlink(missing_ok=True)
            row["download_status"] = "invalid_audio"
            row["exclusion_or_error_reason"] = notes
            continue

        if digest in seen_sha256:
            part_path.unlink(missing_ok=True)
            row["download_status"] = "skipped_duplicate"
            row["exclusion_or_error_reason"] = f"exact_sha256_duplicate:{seen_sha256[digest]}"
            continue

        seen_sha256[digest] = row["candidate_id"]
        ext = _FORMAT_TO_EXT.get(det_fmt, ".bin")
        sp_dir.mkdir(parents=True, exist_ok=True)
        final_path = pm.ensure_within_root(sp_dir / f"{safe_cid}{ext}")
        shutil.move(str(part_path), str(final_path))
        row["local_relative_path"] = pm.relative_posix(final_path)
        row["download_status"] = "downloaded_valid"
        downloaded_count_by_sp[sp_id] += 1
        total_bytes_downloaded += final_path.stat().st_size

    if tmp_dir.exists() and not any(tmp_dir.iterdir()):
        tmp_dir.rmdir()

    # Write manifest & failed CSV.
    man_path = pm.metadata_dir / "phase3_audio_manifest.csv"
    with man_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=AUDIO_MANIFEST_HEADERS)
        w.writeheader()
        for r in all_rows:
            w.writerow({h: r.get(h, "") for h in AUDIO_MANIFEST_HEADERS})

    fail_path = pm.reports_dir / "phase3_audio_failed_downloads.csv"
    with fail_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=AUDIO_FAILED_HEADERS)
        w.writeheader()
        for r in all_rows:
            if r["download_status"] in {"failed", "invalid_audio", "excluded", "skipped_duplicate"}:
                w.writerow(
                    {
                        "candidate_id": r["candidate_id"],
                        "species_id": r["species_id"],
                        "scientific_name": r["scientific_name"],
                        "dataset_source": r["dataset_source"],
                        "recording_or_obs_id": r["recording_or_obs_id"],
                        "audio_url": r["audio_url"],
                        "download_status": r["download_status"],
                        "licence_normalized": r["licence_normalized"],
                        "http_status": r["http_status"],
                        "reason": r["exclusion_or_error_reason"],
                        "logged_at_utc": r["updated_at_utc"],
                    }
                )

    valid_rows = [r for r in all_rows if r["download_status"] in {"downloaded_valid", "skipped_existing_valid"}]
    status_counts = Counter(r["download_status"] for r in all_rows)
    by_format = Counter(r["detected_format"] for r in valid_rows)
    by_source = Counter(r["dataset_source"] for r in valid_rows)
    by_licence = Counter(r["licence_normalized"] for r in valid_rows)
    by_cat = Counter(r["biological_category"] for r in valid_rows)
    by_sp = Counter(r["scientific_name"] for r in valid_rows)
    total_bytes = sum(int(r["file_size_bytes"]) for r in valid_rows if r.get("file_size_bytes", "").isdigit())

    species_without_audio = [
        sp["scientific_name"]
        for sp in target_species
        if by_sp.get(strip_author_citation(sp["scientific_name"]), 0) == 0
    ]

    report: dict[str, Any] = {
        "schema_version": "3.audio.1",
        "generated_at_utc": _utc_now_iso(),
        "approved_licence_policy": sorted(APPROVED_LICENCES),
        "max_per_species": max_per_species,
        "xeno_canto_status": xc_status,
        "macaulay_library_status": {
            "status": "excluded_copyrighted",
            "note": "Contributors retain copyright; mass/personal downloads require explicit Cornell Lab licensing agreement.",
        },
        "total_candidates_inspected": len(all_rows),
        "total_downloaded_valid": len(valid_rows),
        "status_breakdown": dict(status_counts),
        "formats_valid": dict(by_format),
        "sources_valid": dict(by_source),
        "licences_valid": dict(by_licence),
        "counts_by_category": dict(by_cat),
        "counts_by_species": {
            sp["scientific_name"]: by_sp.get(strip_author_citation(sp["scientific_name"]), 0)
            for sp in target_species
        },
        "species_without_audio": species_without_audio,
        "total_storage_bytes": total_bytes,
        "total_storage_mb": round(total_bytes / (1024 * 1024), 2),
        "duration_measurement_note": (
            "WAV durations are measured via Python stdlib 'wave'. Compressed formats (MP3/M4A/OGG/FLAC/WEBM) "
            "are validated via magic-byte headers; duration is left blank because ffprobe/mutagen are not installed."
        ),
        "source_api_stats": source_stats,
    }

    json_path = pm.reports_dir / "phase3_audio_download_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Phase 3 – Biodiversity Audio Acquisition Report",
        "",
        f"Generated: `{report['generated_at_utc']}`",
        "",
        "## Summary",
        "",
        f"- **Audio candidates inspected:** {report['total_candidates_inspected']:,}",
        f"- **Successfully downloaded & validated:** **{report['total_downloaded_valid']:,}**",
        f"- **Status breakdown:** `{dict(status_counts)}`",
        f"- **Formats (valid):** `{dict(by_format)}`",
        f"- **Sources (valid):** `{dict(by_source)}`",
        f"- **Licences (valid):** `{dict(by_licence)}`",
        f"- **Total audio storage:** **{report['total_storage_mb']:.2f} MB**",
        f"- **Species without approved downloadable audio:** {len(species_without_audio)} / {len(target_species)}",
        "",
        "## Source Access & Licensing Notes",
        "",
        f"- **Xeno-canto:** `{xc_status['status']}` — {xc_status['note']}",
        "- **Macaulay Library:** `excluded_copyrighted` — not downloaded (explicit Cornell Lab licence required).",
        "- **iNaturalist Sounds & GBIF Sound:** queried with strict `CC0`/`CC-BY`/`CC-BY-SA` filters.",
        "",
        "## Per-Species Audio Counts",
        "",
        "| Category | Scientific Name | Common Name | Downloaded Valid | iNat Total (Any Lic) | GBIF Total (Any Lic) |",
        "|---|---|---|---:|---:|---:|",
    ]
    for sp in target_species:
        sci = strip_author_citation(sp["scientific_name"])
        st = source_stats.get(sci, {})
        lines.append(
            f"| {sp['category']} | *{sci}* | {sp['common_name']} | **{by_sp.get(sci, 0)}** | "
            f"{st.get('inat_total_any_licence_global', 'n/a')} | {st.get('gbif_total_any_licence_global', 'n/a')} |"
        )
    lines.extend(["", "## Limitations", "", f"- {report['duration_measurement_note']}"])
    md_path = pm.reports_dir / "phase3_audio_download_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_audio_acquisition()
    print(
        f"Audio acquisition complete: inspected={rep['total_candidates_inspected']}, "
        f"valid={rep['total_downloaded_valid']}, "
        f"species_without_audio={len(rep['species_without_audio'])}, "
        f"storage_mb={rep['total_storage_mb']:.2f}"
    )
