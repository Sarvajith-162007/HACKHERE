"""Phase 3B: Expand and diversify the biodiversity audio dataset across all 18 animal species.

Safeguards:
- Preserves all 36 existing validated recordings from phase3_audio_manifest.csv (never overwrites).
- Does NOT touch or redownload any image files or image manifests.
- Keeps the approved 22-species shortlist unchanged (targets the 18 animal species; 4 plants excluded).
- Strictly enforces CC0, CC-BY, CC-BY-SA only (excludes NC, ND, unclear, missing attribution).
- Stores environmental background sounds separately under datasets/audio/environmental_background/.
- Uses pure-stdlib audio validation (PCM WAV, IEEE float WAV, EXTENSIBLE WAV, FLAC, M4A, OGG, MP3, AAC).
- Never fabricates recordings, counts, or metadata to hit planning targets.
"""

from __future__ import annotations

import csv
import html
import json
import re
import shutil
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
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
from src.dataset.audio_acquisition import (
    _FORMAT_TO_EXT,
    _check_biological_observation,
    _download_audio_file,
    _extract_inat_obs_id,
    _is_valid_audio_url,
    _parse_inat_location,
    detect_audio_format_and_duration,
    probe_xeno_canto_status,
)
from src.dataset.dataset_discovery import (
    MetadataClient,
    classify_geography,
    format_geography_tags,
)
from src.dataset.taxonomy_mapper import make_species_id, strip_author_citation
from src.preprocessing.image_validator import compute_sha256
from src.utils.logging_config import get_logger
from src.utils.path_manager import PathManager

logger = get_logger("dataset.phase3b_audio")

USER_AGENT = (
    "HACKHERE-BeyondTheCanopy/0.5 (OOTY HACKS 2026 biodiversity bioacoustics; "
    "https://github.com/visipedia; CC0/CC-BY/CC-BY-SA only, rate-limited)"
)

ANIMAL_SHORTLIST: list[dict[str, str]] = [sp for sp in DEFAULT_SHORTLIST if sp["kingdom"] == "animals"]
PLANT_SHORTLIST: list[dict[str, str]] = [sp for sp in DEFAULT_SHORTLIST if sp["kingdom"] == "plants"]

MIN_TARGET = 50
PREFERRED_TARGET = 200

PHASE3B_HEADERS: list[str] = [
    "candidate_id",
    "origin",  # "existing_phase3" | "new_phase3b"
    "record_role",  # "animal_vocalisation" | "environmental_background"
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
    "codec_or_header_notes",
    "duration_seconds",
    "duration_source",
    "file_size_bytes",
    "sha256",
    "geographical_coverage",
    "latitude",
    "longitude",
    "recording_date",
    "season_hint",
    "call_type_hint",
    "description",
    "biological_observation_check",
    "download_status",  # "downloaded_valid" | "existing_phase3_preserved" | "skipped_duplicate" | "excluded" | "failed" | "invalid_audio"
    "exclusion_or_error_reason",
    "http_status",
    "local_relative_path",
    "updated_at_utc",
]

COVERAGE_HEADERS: list[str] = [
    "kingdom",
    "category",
    "species_id",
    "scientific_name",
    "common_name",
    "candidates_inspected",
    "existing_phase3_valid",
    "new_phase3b_valid",
    "total_valid_distinct",
    "meets_min_50",
    "meets_preferred_100",
    "unique_geo_regions",
    "unique_seasons",
    "call_type_hints",
    "formats",
    "total_mb",
]

EXCLUSION_HEADERS: list[str] = [
    "candidate_id",
    "record_role",
    "species_id",
    "scientific_name",
    "dataset_source",
    "recording_or_obs_id",
    "audio_url",
    "licence_normalized",
    "download_status",
    "http_status",
    "reason",
    "logged_at_utc",
]

_CALL_TYPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("alarm", re.compile(r"\balarm\b", re.IGNORECASE)),
    ("song", re.compile(r"\bsong\b|\bsinging\b", re.IGNORECASE)),
    ("call", re.compile(r"\bcall\b|\bcalling\b|\bmeow\b|\broar\b|\bbark\b|\bcroak\b|\bmating\b", re.IGNORECASE)),
    ("chorus", re.compile(r"\bchorus\b|\bgroup\b|\bflock\b|\bmultiple\b", re.IGNORECASE)),
    ("scream_honk", re.compile(r"\bscream\b|\bhonk\b|\bshriek\b|\bscreech\b", re.IGNORECASE)),
    ("duet_display", re.compile(r"\bduet\b|\bdisplay\b|\bcourtship\b", re.IGNORECASE)),
)

_ENV_QUERIES: tuple[tuple[str, str], ...] = (
    ("rain_forest", "filetype:audio forest rain ambience"),
    ("tropical_forest", "filetype:audio tropical forest birds ambient"),
    ("stream_water", "filetype:audio mountain stream water sound"),
    ("wind_leaves", "filetype:audio wind trees leaves"),
    ("night_ambience", "filetype:audio night crickets ambience"),
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _strip_html(text: str | None) -> str:
    if not text:
        return ""
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", str(text))).split())


def infer_season_hint(date_str: str | None) -> str:
    """Extract coarse meteorological season tag strictly from an ISO date month."""
    if not date_str:
        return "unknown"
    m = re.match(r"^\d{4}-(\d{2})", str(date_str).strip())
    if not m:
        return "unknown"
    month = int(m.group(1))
    if month in (12, 1, 2):
        return "winter_DJF"
    if month in (3, 4, 5):
        return "pre_monsoon_MAM"
    if month in (6, 7, 8, 9):
        return "monsoon_JJAS"
    if month in (10, 11):
        return "post_monsoon_ON"
    return "unknown"


def infer_call_type_hint(description: str | None) -> str:
    if not description:
        return "unspecified"
    hits = [label for label, pat in _CALL_TYPE_PATTERNS if pat.search(description)]
    return ";".join(hits) if hits else "unspecified"


def _make_row(
    *,
    candidate_id: str,
    origin: str,
    record_role: str,
    species_id: str,
    kingdom: str,
    category: str,
    scientific_name: str,
    common_name: str,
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
    norm_lic, lic_status = normalize_licence(licence_raw)
    clean_desc = _strip_html(description)[:500]
    return {
        "candidate_id": candidate_id,
        "origin": origin,
        "record_role": record_role,
        "species_id": species_id,
        "kingdom": kingdom,
        "biological_category": category,
        "scientific_name": scientific_name,
        "common_name": common_name,
        "dataset_source": dataset_source,
        "recording_or_obs_id": recording_or_obs_id,
        "external_inat_obs_id": external_inat_obs_id,
        "original_observation_url": original_observation_url,
        "audio_url": audio_url,
        "licence_raw": licence_raw,
        "licence_normalized": norm_lic,
        "licence_status": lic_status,
        "author": _strip_html(author),
        "attribution": _strip_html(attribution),
        "attribution_status": attribution_status,
        "reported_format": reported_format,
        "detected_format": "",
        "codec_or_header_notes": "",
        "duration_seconds": "" if duration_seconds is None else str(duration_seconds),
        "duration_source": duration_source,
        "file_size_bytes": "",
        "sha256": "",
        "geographical_coverage": geographical_coverage,
        "latitude": "" if latitude is None else str(latitude),
        "longitude": "" if longitude is None else str(longitude),
        "recording_date": recording_date,
        "season_hint": infer_season_hint(recording_date),
        "call_type_hint": infer_call_type_hint(clean_desc),
        "description": clean_desc,
        "biological_observation_check": bio_check,
        "download_status": "pending",
        "exclusion_or_error_reason": "",
        "http_status": "",
        "local_relative_path": "",
        "updated_at_utc": _utc_now_iso(),
    }


def load_existing_phase3_audio(pm: PathManager) -> list[dict[str, str]]:
    """Load and preserve all existing validated recordings from phase3_audio_manifest.csv."""
    old_man = pm.metadata_dir / "phase3_audio_manifest.csv"
    preserved: list[dict[str, str]] = []
    if not old_man.exists():
        return preserved
    with old_man.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("download_status") not in {"downloaded_valid", "skipped_existing_valid"}:
                continue
            rel = r.get("local_relative_path", "")
            disk_path = pm.root / rel if rel else None
            if not disk_path or not disk_path.exists():
                continue
            ok_aud, det_fmt, dur, dur_src, notes = detect_audio_format_and_duration(disk_path)
            if not ok_aud:
                continue
            preserved.append(
                {
                    "candidate_id": r["candidate_id"],
                    "origin": "existing_phase3",
                    "record_role": "animal_vocalisation",
                    "species_id": r["species_id"],
                    "kingdom": r["kingdom"],
                    "biological_category": r["biological_category"],
                    "scientific_name": r["scientific_name"],
                    "common_name": r["common_name"],
                    "dataset_source": r["dataset_source"],
                    "recording_or_obs_id": r["recording_or_obs_id"],
                    "external_inat_obs_id": r["external_inat_obs_id"],
                    "original_observation_url": r["original_observation_url"],
                    "audio_url": r["audio_url"],
                    "licence_raw": r["licence_raw"],
                    "licence_normalized": r["licence_normalized"],
                    "licence_status": r["licence_status"],
                    "author": r["author"],
                    "attribution": r["attribution"],
                    "attribution_status": r["attribution_status"],
                    "reported_format": r["reported_format"],
                    "detected_format": det_fmt,
                    "codec_or_header_notes": notes,
                    "duration_seconds": "" if dur is None else str(dur),
                    "duration_source": dur_src,
                    "file_size_bytes": str(disk_path.stat().st_size),
                    "sha256": r["sha256"] or compute_sha256(disk_path),
                    "geographical_coverage": r["geographical_coverage"],
                    "latitude": r["latitude"],
                    "longitude": r["longitude"],
                    "recording_date": r["recording_date"],
                    "season_hint": infer_season_hint(r["recording_date"]),
                    "call_type_hint": infer_call_type_hint(r["description"]),
                    "description": r["description"],
                    "biological_observation_check": r["biological_observation_check"],
                    "download_status": "existing_phase3_preserved",
                    "exclusion_or_error_reason": "",
                    "http_status": r.get("http_status", "200"),
                    "local_relative_path": rel,
                    "updated_at_utc": r.get("updated_at_utc", _utc_now_iso()),
                }
            )
    return preserved


def discover_inat_sounds_paginated(
    client: MetadataClient,
    species: dict[str, str],
    max_candidates: int = 260,
    per_page: int = 100,
    max_pages: int = 3,
) -> list[dict[str, str]]:
    """Paginated iNaturalist v1 sound search (WG -> India -> Global), 1 clip per observation."""
    sci = strip_author_citation(species["scientific_name"])
    sp_id = make_species_id(sci)
    base_url = "https://api.inaturalist.org/v1/observations"
    wg_box = {
        "swlat": WESTERN_GHATS_LAT_MIN,
        "swlng": WESTERN_GHATS_LON_MIN,
        "nelat": WESTERN_GHATS_LAT_MAX,
        "nelng": WESTERN_GHATS_LON_MAX,
    }
    rows: list[dict[str, str]] = []
    seen_obs: set[str] = set()

    for scope_name, extra in (("wg", wg_box), ("global", {})):
        if len(rows) >= max_candidates:
            break
        for page in range(1, max_pages + 1):
            if len(rows) >= max_candidates:
                break
            try:
                data, _ = client.get_json(
                    base_url,
                    params={
                        "taxon_name": sci,
                        "sounds": "true",
                        "quality_grade": "research",
                        "sound_license": "cc0,cc-by,cc-by-sa",
                        "per_page": per_page,
                        "page": page,
                        "order_by": "votes",
                        **extra,
                    },
                    cache_name=f"phase3b_audio/inat_{sp_id}_{scope_name}_p{page}.json",
                )
            except Exception as exc:
                logger.warning("iNat sound search failed for %s (%s p%d): %s", sci, scope_name, page, exc)
                break

            results = data.get("results", []) or []
            if not results:
                break

            for obs in results:
                obs_id = str(obs.get("id") or "")
                if not obs_id or obs_id in seen_obs:
                    continue
                taxon = obs.get("taxon") or {}
                if strip_author_citation(str(taxon.get("name") or "")).lower() != sci.lower():
                    continue
                seen_obs.add(obs_id)

                lat, lon = _parse_inat_location(obs.get("location"))
                geo_tags = classify_geography(latitude=lat, longitude=lon)
                obs_uri = str(obs.get("uri") or f"https://www.inaturalist.org/observations/{obs_id}")
                user = obs.get("user") or {}
                author = str(user.get("name") or user.get("login") or "").strip()
                desc = str(obs.get("description") or "")
                rec_date = str(obs.get("observed_on") or "")

                # Keep ONLY the first sound per observation so recordings stay independent.
                for s in (obs.get("sounds") or [])[:1]:
                    sound_id = str(s.get("id") or "")
                    raw_lic = str(s.get("license_code") or "").strip()
                    norm_lic, _ = normalize_licence(raw_lic)
                    attrib = str(s.get("attribution") or "").strip()
                    attrib_src = "sound.attribution" if attrib else ""
                    if not attrib and author and norm_lic != "CC0":
                        attrib = author
                        attrib_src = "obs.user"
                    attrib_status = evaluate_attribution_policy(attrib, attrib_src, norm_lic)
                    bio_check = _check_biological_observation(desc, "HUMAN_OBSERVATION")

                    rows.append(
                        _make_row(
                            candidate_id=f"inat_snd_{obs_id}_{sound_id}",
                            origin="new_phase3b",
                            record_role="animal_vocalisation",
                            species_id=sp_id,
                            kingdom=species["kingdom"],
                            category=species["category"],
                            scientific_name=sci,
                            common_name=str(taxon.get("preferred_common_name") or species.get("common_name") or ""),
                            dataset_source="iNaturalist_Sound",
                            recording_or_obs_id=f"{obs_id}:{sound_id}",
                            external_inat_obs_id=obs_id,
                            original_observation_url=obs_uri,
                            audio_url=str(s.get("file_url") or "").strip(),
                            licence_raw=raw_lic,
                            author=author,
                            attribution=attrib,
                            attribution_status=attrib_status,
                            reported_format=str(s.get("file_content_type") or "").strip(),
                            geographical_coverage=format_geography_tags(geo_tags),
                            latitude=lat,
                            longitude=lon,
                            recording_date=rec_date,
                            description=desc,
                            bio_check=bio_check,
                        )
                    )
            if len(results) < per_page:
                break
    return rows


def discover_gbif_sounds_paginated(
    client: MetadataClient,
    species: dict[str, str],
    max_candidates: int = 260,
) -> list[dict[str, str]]:
    """Paginated GBIF Sound search capturing non-iNaturalist publishers as well."""
    sci = strip_author_citation(species["scientific_name"])
    sp_id = make_species_id(sci)
    base_url = "https://api.gbif.org/v1/occurrence/search"
    rows: list[dict[str, str]] = []
    seen_occ: set[str] = set()

    for scope_name, extra in (("wg", {"country": "IN", "geometry": WESTERN_GHATS_WKT}), ("global", {})):
        if len(rows) >= max_candidates:
            break
        cache_file = client.cache_dir / f"phase3b_audio/gbif_{sp_id}_{scope_name}.json"
        try:
            if cache_file.exists():
                data = json.loads(cache_file.read_text(encoding="utf-8"))
            else:
                params: list[tuple[str, Any]] = [
                    ("scientificName", sci),
                    ("mediaType", "Sound"),
                    ("limit", min(max_candidates, 300)),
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

                for idx, media in enumerate((occ.get("media") or [])[:1]):
                    mtype = str(media.get("type") or "").strip().lower()
                    if mtype not in {"sound", "audio"}:
                        continue
                    url = str(media.get("identifier") or "").strip()
                    raw_lic = str(media.get("license") or occ_lic).strip()
                    norm_lic, _ = normalize_licence(raw_lic)
                    attrib, attrib_src, author = recover_gbif_attribution(occ, media)
                    attrib_status = evaluate_attribution_policy(attrib, attrib_src, norm_lic)
                    bio_check = _check_biological_observation(desc, basis)

                    rows.append(
                        _make_row(
                            candidate_id=f"gbif_snd_{occ_key}_{idx}",
                            origin="new_phase3b",
                            record_role="animal_vocalisation",
                            species_id=sp_id,
                            kingdom=species["kingdom"],
                            category=species["category"],
                            scientific_name=sci,
                            common_name=species.get("common_name", ""),
                            dataset_source="GBIF_Sound",
                            recording_or_obs_id=occ_key,
                            external_inat_obs_id=inat_obs,
                            original_observation_url=occ_url,
                            audio_url=url,
                            licence_raw=raw_lic,
                            author=author,
                            attribution=attrib,
                            attribution_status=attrib_status,
                            reported_format=str(media.get("format") or "").strip(),
                            geographical_coverage=format_geography_tags(geo_tags),
                            latitude=float(lat) if lat is not None else None,
                            longitude=float(lon) if lon is not None else None,
                            recording_date=rec_date,
                            description=desc or str(media.get("description") or ""),
                            bio_check=bio_check,
                        )
                    )
        except Exception as exc:
            logger.warning("GBIF sound search failed for %s (%s): %s", sci, scope_name, exc)
    return rows


def discover_wikimedia_audio(
    client: MetadataClient,
    query_str: str,
    *,
    cache_key: str,
    record_role: str,
    species_id: str,
    kingdom: str,
    category: str,
    scientific_name: str,
    common_name: str,
    require_scientific_in_text: bool = True,
    limit: int = 30,
) -> list[dict[str, str]]:
    """Query Wikimedia Commons MediaWiki API for CC0/CC-BY/CC-BY-SA audio files."""
    api_url = "https://commons.wikimedia.org/w/api.php"
    rows: list[dict[str, str]] = []
    try:
        data, _ = client.get_json(
            api_url,
            params={
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrnamespace": 6,  # File:
                "gsrlimit": min(limit, 50),
                "gsrsearch": query_str,
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
            },
            cache_name=f"phase3b_audio/wm_{cache_key}.json",
        )
    except Exception as exc:
        logger.warning("Wikimedia audio search failed (%s): %s", cache_key, exc)
        return rows

    pages = (data.get("query") or {}).get("pages") or {}
    sci_lower = scientific_name.lower()
    for page_id, page in pages.items():
        title = str(page.get("title") or "")
        ii_list = page.get("imageinfo") or []
        if not ii_list:
            continue
        ii = ii_list[0]
        mime = str(ii.get("mime") or "").lower()
        if not mime.startswith(("audio/", "application/ogg")):
            continue
        extmeta = ii.get("extmetadata") or {}
        desc_text = _strip_html((extmeta.get("ImageDescription") or {}).get("value"))
        combined_text = f"{title} {desc_text}".lower()
        # Refuse unrelated species hits by requiring exact scientific name in title/description.
        if require_scientific_in_text and sci_lower not in combined_text:
            continue

        lic_short = str((extmeta.get("LicenseShortName") or {}).get("value") or "").strip()
        lic_url = str((extmeta.get("LicenseUrl") or {}).get("value") or "").strip()
        raw_lic = lic_url or lic_short
        norm_lic, _ = normalize_licence(raw_lic)
        artist = _strip_html((extmeta.get("Artist") or {}).get("value"))
        credit = _strip_html((extmeta.get("Credit") or {}).get("value"))
        attrib = f"{artist} ({lic_short})".strip() if artist else credit
        attrib_status = evaluate_attribution_policy(attrib, "extmetadata.Artist", norm_lic)
        dur = ii.get("duration")
        dur_val = float(dur) if isinstance(dur, (int, float)) and dur > 0 else None
        date_raw = _strip_html((extmeta.get("DateTimeOriginal") or {}).get("value"))
        date_match = re.search(r"(\d{4}-\d{2}-\d{2})", date_raw)
        rec_date = date_match.group(1) if date_match else ""

        rows.append(
            _make_row(
                candidate_id=f"wm_snd_{page_id}",
                origin="new_phase3b",
                record_role=record_role,
                species_id=species_id,
                kingdom=kingdom,
                category=category,
                scientific_name=scientific_name,
                common_name=common_name,
                dataset_source="Wikimedia_Commons",
                recording_or_obs_id=str(page_id),
                external_inat_obs_id="",
                original_observation_url=str(ii.get("descriptionurl") or f"https://commons.wikimedia.org/?curid={page_id}"),
                audio_url=str(ii.get("url") or "").strip(),
                licence_raw=raw_lic,
                author=artist,
                attribution=attrib,
                attribution_status=attrib_status,
                reported_format=mime,
                geographical_coverage="global",
                latitude=None,
                longitude=None,
                recording_date=rec_date,
                description=f"{title} | {desc_text}",
                bio_check="environmental_background" if record_role == "environmental_background" else "biological_observation",
                duration_seconds=dur_val,
                duration_source="wikimedia_api" if dur_val is not None else "unavailable",
            )
        )
    return rows


def run_phase3b_expansion(
    root_dir: str | Path | None = None,
    target_per_species: int = PREFERRED_TARGET,
    max_env_recordings: int = 15,
    max_new_storage_mb: float = 1200.0,
    max_workers: int = 3,
) -> dict[str, Any]:
    """Expand audio dataset across all 18 animal species plus separate environmental audio."""
    pm = PathManager.from_root(root_dir)
    pm.ensure_core_dirs()
    audio_root = pm.datasets_dir / "audio"
    audio_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = pm.datasets_dir / "tmp_audio_3b"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    client = MetadataClient(cache_dir=pm.datasets_dir / "raw_metadata", min_delay_seconds=0.30, user_agent=USER_AGENT)
    xc_status = probe_xeno_canto_status(client)

    # 1. Preserve all existing 36 validated Phase 3 audio files untouched.
    existing_rows = load_existing_phase3_audio(pm)
    seen_urls: set[str] = {r["audio_url"].split("?", 1)[0].strip().lower() for r in existing_rows if r.get("audio_url")}
    seen_inat_obs: dict[str, str] = {
        r["external_inat_obs_id"]: r["dataset_source"] for r in existing_rows if r.get("external_inat_obs_id")
    }
    seen_sha256: dict[str, str] = {r["sha256"]: r["candidate_id"] for r in existing_rows if r.get("sha256")}
    existing_count_by_sp: Counter[str] = Counter(r["species_id"] for r in existing_rows)

    # 2. Discover new candidates across all 18 animal species.
    new_candidates: list[dict[str, str]] = []
    for sp in ANIMAL_SHORTLIST:
        sci = strip_author_citation(sp["scientific_name"])
        sp_id = make_species_id(sci)
        new_candidates.extend(discover_inat_sounds_paginated(client, sp, max_candidates=260))
        new_candidates.extend(discover_gbif_sounds_paginated(client, sp, max_candidates=260))
        new_candidates.extend(
            discover_wikimedia_audio(
                client,
                f'filetype:audio "{sci}"',
                cache_key=sp_id,
                record_role="animal_vocalisation",
                species_id=sp_id,
                kingdom=sp["kingdom"],
                category=sp["category"],
                scientific_name=sci,
                common_name=sp["common_name"],
                require_scientific_in_text=True,
                limit=30,
            )
        )

    # 3. Discover separate environmental background recordings (NEVER labeled as animal species).
    env_candidates: list[dict[str, str]] = []
    for env_key, q in _ENV_QUERIES:
        env_candidates.extend(
            discover_wikimedia_audio(
                client,
                q,
                cache_key=f"env_{env_key}",
                record_role="environmental_background",
                species_id=env_key,
                kingdom="environment",
                category="environmental_background",
                scientific_name="environmental_background",
                common_name=env_key.replace("_", " ").title(),
                require_scientific_in_text=False,
                limit=10,
            )
        )

    all_new = new_candidates + env_candidates
    # Prefer iNaturalist_Sound -> Wikimedia_Commons -> GBIF_Sound; WG -> India -> Global.
    def _rank(r: dict[str, str]) -> tuple[int, int, int, str]:
        geo_r = 0 if "western_ghats" in r["geographical_coverage"] else (1 if "india" in r["geographical_coverage"] else 2)
        src_r = {"iNaturalist_Sound": 0, "Wikimedia_Commons": 1, "GBIF_Sound": 2}.get(r["dataset_source"], 3)
        role_r = 0 if r["record_role"] == "animal_vocalisation" else 1
        return (role_r, geo_r, src_r, r["candidate_id"])

    all_new.sort(key=_rank)

    # Filter & deduplicate BEFORE downloading.
    to_download: list[dict[str, str]] = []
    planned_by_sp: Counter[str] = Counter(existing_count_by_sp)
    planned_env = 0
    for row in all_new:
        if row["licence_status"] != "approved" or row["licence_normalized"] not in APPROVED_LICENCES:
            row["download_status"] = "excluded"
            row["exclusion_or_error_reason"] = f"licence_{row['licence_status']}:{row['licence_normalized']}"
            continue
        if row["licence_normalized"] in {"CC-BY", "CC-BY-SA"} and row["attribution_status"] == "missing_required":
            row["download_status"] = "excluded"
            row["exclusion_or_error_reason"] = "missing_required_attribution"
            continue
        if row["record_role"] == "animal_vocalisation" and row["biological_observation_check"] != "biological_observation":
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
        if inat_obs and inat_obs in seen_inat_obs:
            row["download_status"] = "skipped_duplicate"
            row["exclusion_or_error_reason"] = "duplicate_observation_id"
            continue

        if row["record_role"] == "environmental_background":
            if planned_env >= max_env_recordings:
                row["download_status"] = "excluded"
                row["exclusion_or_error_reason"] = "exceeds_env_cap"
                continue
            planned_env += 1
        else:
            if planned_by_sp[row["species_id"]] >= target_per_species:
                row["download_status"] = "excluded"
                row["exclusion_or_error_reason"] = "exceeds_species_target"
                continue
            planned_by_sp[row["species_id"]] += 1

        seen_urls.add(url_key)
        if inat_obs:
            seen_inat_obs[inat_obs] = row["dataset_source"]
        to_download.append(row)

    # Save full candidate CSV right away.
    cand_csv = pm.metadata_dir / "phase3b_audio_candidates.csv"
    with cand_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PHASE3B_HEADERS)
        w.writeheader()
        for r in existing_rows + all_new:
            w.writerow({h: r.get(h, "") for h in PHASE3B_HEADERS})

    # Concurrent polite downloads with strict storage cap.
    storage_lock = threading.Lock()
    hash_lock = threading.Lock()
    new_bytes_used = 0
    max_new_bytes = int(max_new_storage_mb * 1024 * 1024)
    local = threading.local()

    def _get_sess() -> requests.Session:
        s = getattr(local, "session", None)
        if s is None:
            s = requests.Session()
            s.headers.update({"User-Agent": USER_AGENT})
            local.session = s
        return s

    def _worker(row: dict[str, str]) -> dict[str, str]:
        nonlocal new_bytes_used
        with storage_lock:
            if new_bytes_used >= max_new_bytes:
                row["download_status"] = "excluded"
                row["exclusion_or_error_reason"] = "exceeds_total_storage_cap"
                return row

        safe_cid = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in row["candidate_id"])
        part_path = tmp_dir / f"{safe_cid}.part"
        ok_dl, http_code, err_msg = _download_audio_file(_get_sess(), row["audio_url"], part_path, max_retries=2)
        row["http_status"] = http_code
        row["updated_at_utc"] = _utc_now_iso()
        if not ok_dl:
            part_path.unlink(missing_ok=True)
            row["download_status"] = "failed"
            row["exclusion_or_error_reason"] = err_msg
            return row

        ok_aud, det_fmt, dur, dur_src, notes = detect_audio_format_and_duration(part_path)
        size_b = part_path.stat().st_size
        digest = compute_sha256(part_path)
        row["detected_format"] = det_fmt
        row["codec_or_header_notes"] = notes
        if dur is not None:
            row["duration_seconds"] = str(dur)
            row["duration_source"] = dur_src
        row["file_size_bytes"] = str(size_b)
        row["sha256"] = digest

        if not ok_aud:
            part_path.unlink(missing_ok=True)
            row["download_status"] = "invalid_audio"
            row["exclusion_or_error_reason"] = notes
            return row

        with hash_lock:
            if digest in seen_sha256:
                part_path.unlink(missing_ok=True)
                row["download_status"] = "skipped_duplicate"
                row["exclusion_or_error_reason"] = f"exact_sha256_duplicate:{seen_sha256[digest]}"
                return row
            seen_sha256[digest] = row["candidate_id"]

        ext = _FORMAT_TO_EXT.get(det_fmt, ".bin")
        if row["record_role"] == "environmental_background":
            dest_dir = pm.ensure_within_root(audio_root / "environmental_background")
        else:
            dest_dir = pm.ensure_within_root(audio_root / row["biological_category"] / row["species_id"])
        dest_dir.mkdir(parents=True, exist_ok=True)
        final_path = pm.ensure_within_root(dest_dir / f"{safe_cid}{ext}")
        shutil.move(str(part_path), str(final_path))
        row["local_relative_path"] = pm.relative_posix(final_path)
        row["download_status"] = "downloaded_valid"
        with storage_lock:
            new_bytes_used += size_b
        return row

    logger.info(
        "Phase 3B starting: preserved_existing=%d, candidates_discovered=%d, to_download=%d",
        len(existing_rows),
        len(all_new),
        len(to_download),
    )
    if to_download:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_worker, r) for r in to_download]
            for idx, fut in enumerate(as_completed(futs), 1):
                fut.result()
                if idx % 40 == 0:
                    logger.info("Phase 3B progress: %d/%d downloads processed (%.1f MB new)", idx, len(to_download), new_bytes_used / (1024 * 1024))

    if tmp_dir.exists() and not any(tmp_dir.iterdir()):
        tmp_dir.rmdir()

    final_rows = existing_rows + all_new
    # Write manifest & exclusions CSV.
    man_path = pm.metadata_dir / "phase3b_audio_manifest.csv"
    with man_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PHASE3B_HEADERS)
        w.writeheader()
        for r in final_rows:
            w.writerow({h: r.get(h, "") for h in PHASE3B_HEADERS})

    excl_path = pm.reports_dir / "phase3b_audio_exclusions.csv"
    with excl_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=EXCLUSION_HEADERS)
        w.writeheader()
        for r in final_rows:
            if r["download_status"] in {"excluded", "skipped_duplicate", "failed", "invalid_audio"}:
                w.writerow(
                    {
                        "candidate_id": r["candidate_id"],
                        "record_role": r["record_role"],
                        "species_id": r["species_id"],
                        "scientific_name": r["scientific_name"],
                        "dataset_source": r["dataset_source"],
                        "recording_or_obs_id": r["recording_or_obs_id"],
                        "audio_url": r["audio_url"],
                        "licence_normalized": r["licence_normalized"],
                        "download_status": r["download_status"],
                        "http_status": r["http_status"],
                        "reason": r["exclusion_or_error_reason"],
                        "logged_at_utc": r["updated_at_utc"],
                    }
                )

    # Species coverage CSV (all 18 animal species).
    valid_animal = [
        r for r in final_rows
        if r["record_role"] == "animal_vocalisation" and r["download_status"] in {"downloaded_valid", "existing_phase3_preserved"}
    ]
    valid_env = [
        r for r in final_rows
        if r["record_role"] == "environmental_background" and r["download_status"] == "downloaded_valid"
    ]
    coverage_rows: list[dict[str, str]] = []
    below_50: list[str] = []
    zero_audio: list[str] = []
    for sp in ANIMAL_SHORTLIST:
        sci = strip_author_citation(sp["scientific_name"])
        sp_id = make_species_id(sci)
        sp_all = [r for r in final_rows if r["record_role"] == "animal_vocalisation" and r["species_id"] == sp_id]
        sp_val = [r for r in valid_animal if r["species_id"] == sp_id]
        sp_old = sum(1 for r in sp_val if r["origin"] == "existing_phase3")
        sp_new = sum(1 for r in sp_val if r["origin"] == "new_phase3b")
        total_sp = len(sp_val)
        if total_sp == 0:
            zero_audio.append(sci)
        if total_sp < MIN_TARGET:
            below_50.append(sci)
        geos = sorted({g for r in sp_val for g in r["geographical_coverage"].split(";") if g and g != "unknown"})
        seasons = sorted({r["season_hint"] for r in sp_val if r["season_hint"] != "unknown"})
        calls = sorted({c for r in sp_val for c in r["call_type_hint"].split(";") if c and c != "unspecified"})
        fmts = Counter(r["detected_format"] for r in sp_val)
        sp_bytes = sum(int(r["file_size_bytes"]) for r in sp_val if r.get("file_size_bytes", "").isdigit())
        coverage_rows.append(
            {
                "kingdom": sp["kingdom"],
                "category": sp["category"],
                "species_id": sp_id,
                "scientific_name": sci,
                "common_name": sp["common_name"],
                "candidates_inspected": str(len(sp_all)),
                "existing_phase3_valid": str(sp_old),
                "new_phase3b_valid": str(sp_new),
                "total_valid_distinct": str(total_sp),
                "meets_min_50": "yes" if total_sp >= MIN_TARGET else "no",
                "meets_preferred_100": "yes" if total_sp >= 100 else "no",
                "unique_geo_regions": ";".join(geos) or "none",
                "unique_seasons": ";".join(seasons) or "none",
                "call_type_hints": ";".join(calls) or "none",
                "formats": ";".join(f"{k}:{v}" for k, v in sorted(fmts.items())) or "none",
                "total_mb": f"{sp_bytes / (1024 * 1024):.2f}",
            }
        )

    cov_path = pm.metadata_dir / "phase3b_species_audio_coverage.csv"
    with cov_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COVERAGE_HEADERS)
        w.writeheader()
        w.writerows(coverage_rows)

    all_valid = valid_animal + valid_env
    durations = [float(r["duration_seconds"]) for r in all_valid if r.get("duration_seconds")]
    dur_stats = (
        {
            "measured_count": len(durations),
            "unmeasured_count": len(all_valid) - len(durations),
            "min_sec": round(min(durations), 2),
            "max_sec": round(max(durations), 2),
            "avg_sec": round(sum(durations) / len(durations), 2),
            "total_minutes": round(sum(durations) / 60.0, 2),
        }
        if durations
        else {"measured_count": 0, "unmeasured_count": len(all_valid)}
    )
    total_bytes = sum(int(r["file_size_bytes"]) for r in all_valid if r.get("file_size_bytes", "").isdigit())

    report: dict[str, Any] = {
        "schema_version": "3b.audio.1",
        "generated_at_utc": _utc_now_iso(),
        "approved_licence_policy": sorted(APPROVED_LICENCES),
        "xeno_canto_status": xc_status,
        "insectset459_note": (
            "InsectSet459 covers 459 species of Orthoptera (crickets/grasshoppers/katydids) and Cicadidae (cicadas) ONLY. "
            "All 3 approved insect species (Jamides celeno, Leptosia nina, Neptis hylas) are Lepidoptera (butterflies) "
            "and are not present in InsectSet459."
        ),
        "existing_phase3_preserved": len(existing_rows),
        "new_phase3b_candidates_inspected": len(all_new),
        "total_animal_valid_distinct": len(valid_animal),
        "new_animal_valid_added": len([r for r in valid_animal if r["origin"] == "new_phase3b"]),
        "environmental_background_valid": len(valid_env),
        "total_all_valid_on_disk": len(all_valid),
        "status_breakdown": dict(Counter(r["download_status"] for r in final_rows)),
        "source_distribution_valid_animal": dict(Counter(r["dataset_source"] for r in valid_animal)),
        "licence_distribution_valid_all": dict(Counter(r["licence_normalized"] for r in all_valid)),
        "format_distribution_valid_all": dict(Counter(r["detected_format"] for r in all_valid)),
        "duration_stats": dur_stats,
        "total_storage_bytes": total_bytes,
        "total_storage_mb": round(total_bytes / (1024 * 1024), 2),
        "species_without_audio_count": len(zero_audio),
        "species_without_audio": zero_audio,
        "species_below_min_50_count": len(below_50),
        "species_below_min_50": below_50,
        "diversity_summary_valid_animal": {
            "seasons": dict(Counter(r["season_hint"] for r in valid_animal)),
            "call_types": dict(Counter(r["call_type_hint"] for r in valid_animal)),
            "geography": dict(Counter(
                "western_ghats" if "western_ghats" in r["geographical_coverage"]
                else ("india" if "india" in r["geographical_coverage"] else ("global" if "global" in r["geographical_coverage"] else "unknown"))
                for r in valid_animal
            )),
        },
        "species_coverage": coverage_rows,
    }

    json_path = pm.reports_dir / "phase3b_audio_expansion_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Phase 3B – Biodiversity Audio Expansion Report",
        "",
        f"Generated: `{report['generated_at_utc']}`",
        "",
        "## Summary",
        "",
        f"- **Existing Phase 3 validated recordings preserved:** {report['existing_phase3_preserved']}",
        f"- **New Phase 3B candidates inspected:** {report['new_phase3b_candidates_inspected']:,}",
        f"- **Total valid distinct animal recordings:** **{report['total_animal_valid_distinct']:,}** (+{report['new_animal_valid_added']:,} new)",
        f"- **Separate environmental background recordings:** {report['environmental_background_valid']}",
        f"- **Total valid audio files on disk:** **{report['total_all_valid_on_disk']:,}**",
        f"- **Total audio storage:** **{report['total_storage_mb']:.2f} MB**",
        f"- **Status breakdown:** `{report['status_breakdown']}`",
        f"- **Sources (animal valid):** `{report['source_distribution_valid_animal']}`",
        f"- **Licences (all valid):** `{report['licence_distribution_valid_all']}`",
        f"- **Formats (all valid):** `{report['format_distribution_valid_all']}`",
        f"- **Measured durations:** `{dur_stats}`",
        f"- **Species without audio:** {len(zero_audio)} / {len(ANIMAL_SHORTLIST)}",
        f"- **Species below 50-recording minimum:** {len(below_50)} / {len(ANIMAL_SHORTLIST)}",
        "",
        "## External Source Notes",
        "",
        f"- **Xeno-canto:** `{xc_status['status']}` — {xc_status['note']}",
        f"- **InsectSet459:** {report['insectset459_note']}",
        "- **Macaulay Library:** excluded (copyrighted; requires explicit Cornell Lab licensing).",
        "",
        "## Per-Species Animal Audio Coverage",
        "",
        "| Category | Scientific Name | Common Name | Inspected | Phase 3 | New 3B | Total Valid | ≥50 | Seasons | Formats | MB |",
        "|---|---|---|---:|---:|---:|---:|---|---|---|---:|",
    ]
    for c in coverage_rows:
        lines.append(
            f"| {c['category']} | *{c['scientific_name']}* | {c['common_name']} | {c['candidates_inspected']} | "
            f"{c['existing_phase3_valid']} | {c['new_phase3b_valid']} | **{c['total_valid_distinct']}** | "
            f"{c['meets_min_50']} | {c['unique_seasons']} | {c['formats']} | {c['total_mb']} |"
        )
    lines.extend(
        [
            "",
            "## Acoustic Diversity (Valid Animal Recordings)",
            "",
            f"- **Seasons:** `{report['diversity_summary_valid_animal']['seasons']}`",
            f"- **Call-type hints:** `{report['diversity_summary_valid_animal']['call_types']}`",
            f"- **Geography:** `{report['diversity_summary_valid_animal']['geography']}`",
            "",
            "STOP — awaiting instructions before any preprocessing, splitting, or application work.",
        ]
    )
    md_path = pm.reports_dir / "phase3b_audio_expansion_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_phase3b_expansion()
    print(
        f"Phase 3B complete: animal_valid={rep['total_animal_valid_distinct']} "
        f"(+{rep['new_animal_valid_added']} new), env={rep['environmental_background_valid']}, "
        f"zero={rep['species_without_audio_count']}, below_50={rep['species_below_min_50_count']}, "
        f"storage_mb={rep['total_storage_mb']:.2f}"
    )
