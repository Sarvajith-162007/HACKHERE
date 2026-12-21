"""Phase 3C: Alternative open audio source discovery & acquisition (NO Xeno-canto API).

Preserves all existing Phase 3 / 3B validated audio files (90 animal + 3 env = 93)
and all 4,245 verified image files untouched.

Sources investigated & integrated:
- BioAcoustica / audioBlast API (https://api.audioblast.org/data/recordings/) with
  STRICT exact scientific-name matching (prevents fuzzy taxon mismatches) and
  per-recording licence verification on source detail pages for Tierstimmenarchiv (TSA).
- Additional deep pagination on iNaturalist Sound API (pages 4-8) and GBIF Sound API (offset 300+).
- Investigated & documented (NOT downloaded due to licence/auth/relevance):
  - PeaDetect (Zenodo 18948717): Zenodo metadata says cc-by-4.0, BUT README.txt Section 5.1
    explicitly declares CC BY-NC 4.0 and 87% Xeno-canto CC-BY-NC clips. EXCLUDED.
  - Dryad 10.5061/dryad.866t1g1rh (CC0, 176 GB): Southeast Cameroon rainforest; individual
    identification CSV returned HTTP 401 without auth. EXCLUDED.
  - Freesound API v2: returned HTTP 401 (API credentials required). NOT bypassed.
  - Zenodo species audio search: 0 records attaching audio files (.wav/.mp3/.flac/.ogg/.m4a)
    in top hits for target species.
  - Xeno-canto API: strictly NOT called (no API key available).
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import requests

from src.dataset.acquisition_preview import (
    APPROVED_LICENCES,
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
    detect_audio_format_and_duration,
)
from src.dataset.dataset_discovery import (
    MetadataClient,
    classify_geography,
    format_geography_tags,
)
from src.dataset.phase3b_audio_expansion import (
    ANIMAL_SHORTLIST,
    COVERAGE_HEADERS,
    EXCLUSION_HEADERS,
    MIN_TARGET,
    PHASE3B_HEADERS,
    _make_row,
    discover_inat_sounds_paginated,
    infer_call_type_hint,
    infer_season_hint,
)
from src.dataset.taxonomy_mapper import make_species_id, strip_author_citation
from src.preprocessing.image_validator import compute_sha256
from src.utils.logging_config import get_logger
from src.utils.path_manager import PathManager

logger = get_logger("dataset.phase3c_audio")

USER_AGENT = (
    "HACKHERE-BeyondTheCanopy/0.6 (OOTY HACKS 2026 bioacoustics; "
    "CC0/CC-BY/CC-BY-SA only, rate-limited, no Xeno-canto API)"
)

_TSA_LICENCE_RE = re.compile(
    r"(https?://creativecommons\.org/licenses/[^\s\"'<>]+|https?://creativecommons\.org/publicdomain/zero/[^\s\"'<>]+)",
    re.IGNORECASE,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _normalize_audio_url_key(url: str) -> str:
    """Build a stable dedup key preserving identifying query params like TSA's unique_identifier."""
    cleaned = (url or "").strip()
    if not cleaned:
        return ""
    parsed = urlparse(cleaned)
    base = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}{parsed.path}"
    qs = parse_qs(parsed.query)
    if "unique_identifier" in qs:
        uid = qs["unique_identifier"][0].strip().lower()
        return f"{base}?unique_identifier={uid}"
    return base.lower()


def load_existing_phase3b_audio(pm: PathManager) -> list[dict[str, str]]:
    """Load and preserve all 93 existing validated recordings (90 animal + 3 env)."""
    man_path = pm.metadata_dir / "phase3b_audio_manifest.csv"
    preserved: list[dict[str, str]] = []
    if not man_path.exists():
        return preserved
    with man_path.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("download_status") not in {"downloaded_valid", "existing_phase3_preserved"}:
                continue
            rel = r.get("local_relative_path", "")
            disk_path = pm.root / rel if rel else None
            if not disk_path or not disk_path.exists():
                continue
            row = dict(r)
            row["origin"] = f"preserved_{r.get('origin', 'phase3b')}"
            row["download_status"] = "existing_preserved"
            preserved.append(row)
    return preserved


def verify_tsa_detail_page_licence(
    client: MetadataClient,
    info_url: str,
    rec_id: str,
) -> tuple[str, str]:
    """Verify actual licence declared on Tierstimmenarchiv's own detail HTML page.

    Returns ``(verified_licence_raw, status_note)``.
    Never assumes audioBlast's licence string alone is sufficient (mirrors PeaDetect audit).
    """
    if not info_url:
        return "", "missing_info_url"
    safe_id = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in rec_id)
    cache_file = client.cache_dir / f"phase3c_tsa_pages/{safe_id}.json"
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        return str(cached.get("licence_raw", "")), str(cached.get("note", ""))

    try:
        client._throttle()
        resp = client.session.get(
            info_url,
            headers={"User-Agent": USER_AGENT},
            timeout=20,
        )
        if resp.status_code != 200:
            return "", f"tsa_page_http_{resp.status_code}"
        matches = list(dict.fromkeys(_TSA_LICENCE_RE.findall(resp.text)))
        if not matches:
            result = ("", "no_cc_url_found_on_tsa_page")
        else:
            # Prefer explicit NC/ND match if present (fail safe!).
            nc_or_nd = [u for u in matches if any(tok in u.lower() for tok in ("by-nc", "by-nd"))]
            chosen = nc_or_nd[0] if nc_or_nd else matches[0]
            result = (chosen, "verified_on_tsa_detail_page")
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps({"info_url": info_url, "licence_raw": result[0], "all_matches": matches, "note": result[1]}, indent=2),
            encoding="utf-8",
        )
        return result
    except Exception as exc:
        return "", f"tsa_page_error:{type(exc).__name__}"


def discover_audioblast_non_xc(
    client: MetadataClient,
    species: dict[str, str],
    verify_tsa_pages: bool = True,
) -> list[dict[str, str]]:
    """Query BioAcoustica / audioBlast API with strict exact taxon matching.

    Skips Xeno-canto rows strictly so no Xeno-canto API or Xeno-canto download is used.
    Verifies TSA detail-page licences individually before accepting any TSA recording.
    """
    sci = strip_author_citation(species["scientific_name"])
    sp_id = make_species_id(sci)
    rows: list[dict[str, str]] = []
    try:
        data, _ = client.get_json(
            "https://api.audioblast.org/data/recordings/",
            params={"taxon": sci, "page_size": 500},
            cache_name=f"phase3c_audio/audioblast_{sp_id}.json",
        )
    except Exception as exc:
        logger.warning("audioBlast query failed for %s: %s", sci, exc)
        return rows

    for item in data.get("data", []) or []:
        taxon_val = strip_author_citation(str(item.get("taxon") or ""))
        # CRITICAL: audioBlast fuzzy-matches tokens (e.g. Calotes versicolor -> Strepera versicolor).
        if taxon_val.lower() != sci.lower():
            continue

        src_raw = str(item.get("source") or "").strip()
        # Strictly exclude Xeno-canto rows per Phase 3C instruction.
        if "xeno" in src_raw.lower():
            continue

        rec_id = str(item.get("id") or "").strip()
        file_url = str(item.get("filename") or "").strip()
        info_url = str(item.get("info_url") or "").strip()
        ab_lic = str(item.get("license") or "").strip()
        raw_lic = ab_lic
        lic_note = ""

        # Verify TSA licence directly on Tierstimmenarchiv detail page before accepting.
        if src_raw.upper() == "TSA":
            norm_ab, status_ab = normalize_licence(ab_lic)
            if status_ab == "approved" and verify_tsa_pages:
                tsa_lic, tsa_note = verify_tsa_detail_page_licence(client, info_url, rec_id)
                lic_note = tsa_note
                if tsa_lic:
                    raw_lic = tsa_lic
                else:
                    raw_lic = ""  # Fail safe when source page licence cannot be confirmed.

        norm_lic, _ = normalize_licence(raw_lic)
        author = str(item.get("author") or item.get("rights_holder") or "").strip()
        attrib = f"{author} ({src_raw}; {norm_lic})".strip() if author else str(item.get("rights_holder") or "").strip()
        attrib_status = evaluate_attribution_policy(attrib, f"audioblast.{src_raw}", norm_lic)

        lat = item.get("lat")
        lon = item.get("lon")
        lat_f = float(lat) if isinstance(lat, (int, float)) else None
        lon_f = float(lon) if isinstance(lon, (int, float)) else None
        country = str(item.get("country") or "").strip()
        cc = "IN" if country.lower() == "india" else ""
        geo_tags = classify_geography(country_code=cc, latitude=lat_f, longitude=lon_f)

        dur = item.get("calculated_duration") or item.get("duration")
        dur_f = float(dur) if isinstance(dur, (int, float)) and dur > 0 else None
        rec_date = str(item.get("date") or "").strip()
        name_desc = " | ".join(
            p for p in (
                str(item.get("name") or "").strip(),
                str(item.get("recording_type") or "").strip(),
                str(item.get("locality") or "").strip(),
                country,
                lic_note,
            ) if p
        )
        inat_obs = _extract_inat_obs_id(info_url, str(item.get("name") or ""))
        if not inat_obs and src_raw.lower() == "inaturalist":
            m = re.search(r"iNat(\d+)", str(item.get("name") or ""), re.IGNORECASE)
            if m:
                inat_obs = m.group(1)

        safe_src = src_raw.replace(".", "_").replace(" ", "_")
        rows.append(
            _make_row(
                candidate_id=f"ab_{safe_src}_{rec_id}".replace(":", "_"),
                origin="new_phase3c",
                record_role="animal_vocalisation",
                species_id=sp_id,
                kingdom=species["kingdom"],
                category=species["category"],
                scientific_name=sci,
                common_name=species.get("common_name", ""),
                dataset_source=f"audioBlast:{src_raw}",
                recording_or_obs_id=rec_id,
                external_inat_obs_id=inat_obs,
                original_observation_url=info_url,
                audio_url=file_url,
                licence_raw=raw_lic,
                author=author,
                attribution=attrib,
                attribution_status=attrib_status,
                reported_format=str(item.get("mime") or item.get("calculated_codec") or "").strip(),
                geographical_coverage=format_geography_tags(geo_tags),
                latitude=lat_f,
                longitude=lon_f,
                recording_date=rec_date,
                description=name_desc,
                bio_check="biological_observation",
                duration_seconds=dur_f,
                duration_source="audioblast_api" if dur_f is not None else "unavailable",
            )
        )
    return rows


def discover_gbif_sounds_offset(
    client: MetadataClient,
    species: dict[str, str],
    offset: int = 300,
    limit: int = 300,
) -> list[dict[str, str]]:
    """Fetch additional GBIF Sound pages beyond offset 300 for high-count species."""
    sci = strip_author_citation(species["scientific_name"])
    sp_id = make_species_id(sci)
    base_url = "https://api.gbif.org/v1/occurrence/search"
    cache_file = client.cache_dir / f"phase3c_audio/gbif_{sp_id}_off{offset}.json"
    rows: list[dict[str, str]] = []
    try:
        if cache_file.exists():
            data = json.loads(cache_file.read_text(encoding="utf-8"))
        else:
            params: list[tuple[str, Any]] = [
                ("scientificName", sci),
                ("mediaType", "Sound"),
                ("limit", limit),
                ("offset", offset),
                ("license", "CC0_1_0"),
                ("license", "CC_BY_4_0"),
            ]
            client._throttle()
            resp = client.session.get(
                base_url,
                params=params,
                headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

        for occ in data.get("results", []):
            occ_key = str(occ.get("key") or occ.get("gbifID") or "")
            if not occ_key:
                continue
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
                if str(media.get("type") or "").strip().lower() not in {"sound", "audio"}:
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
                        origin="new_phase3c",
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
                        description=desc,
                        bio_check=bio_check,
                    )
                )
    except Exception as exc:
        logger.warning("GBIF offset %d failed for %s: %s", offset, sci, exc)
    return rows


def run_phase3c_acquisition(
    root_dir: str | Path | None = None,
    target_per_species: int = MIN_TARGET,
    max_file_mb: float = 40.0,
    max_total_new_mb: float = 1500.0,
    max_workers: int = 3,
) -> dict[str, Any]:
    """Run Phase 3C alternative open audio discovery & acquisition (NO Xeno-canto API)."""
    pm = PathManager.from_root(root_dir)
    pm.ensure_core_dirs()
    audio_root = pm.datasets_dir / "audio"
    tmp_dir = pm.datasets_dir / "tmp_audio_3c"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    client = MetadataClient(cache_dir=pm.datasets_dir / "raw_metadata", min_delay_seconds=0.30, user_agent=USER_AGENT)

    # 1. Preserve ALL 93 existing validated recordings (90 animal + 3 env).
    existing_rows = load_existing_phase3b_audio(pm)
    seen_urls: set[str] = {_normalize_audio_url_key(r["audio_url"]) for r in existing_rows if r.get("audio_url")}
    seen_inat_obs: dict[str, str] = {
        r["external_inat_obs_id"]: r["dataset_source"] for r in existing_rows if r.get("external_inat_obs_id")
    }
    seen_sha256: dict[str, str] = {r["sha256"]: r["candidate_id"] for r in existing_rows if r.get("sha256")}
    existing_by_sp: Counter[str] = Counter(
        r["species_id"] for r in existing_rows if r.get("record_role") == "animal_vocalisation"
    )

    # 2. Discover new candidates across alternative sources (NO Xeno-canto API!).
    new_candidates: list[dict[str, str]] = []
    for sp in ANIMAL_SHORTLIST:
        sci = strip_author_citation(sp["scientific_name"])
        sp_id = make_species_id(sci)
        # BioAcoustica / audioBlast (TSA + iNaturalist, XC strictly skipped, TSA pages individually verified!)
        new_candidates.extend(discover_audioblast_non_xc(client, sp, verify_tsa_pages=True))

        # Deep GBIF pagination for high-count species where offset=0 may not cover all approved records.
        if sci in {"Pavo cristatus", "Halcyon smyrnensis", "Duttaphrynus melanostictus", "Panthera pardus"}:
            new_candidates.extend(discover_gbif_sounds_offset(client, sp, offset=300, limit=300))

    # Prioritise zero-count species -> low-count species -> existing, and TSA/iNat -> GBIF.
    def _rank(r: dict[str, str]) -> tuple[int, int, int, str]:
        sp_cnt = existing_by_sp.get(r["species_id"], 0)
        geo_r = 0 if "western_ghats" in r["geographical_coverage"] else (1 if "india" in r["geographical_coverage"] else 2)
        src_r = 0 if "TSA" in r["dataset_source"] else (1 if "iNaturalist" in r["dataset_source"] else 2)
        return (sp_cnt, geo_r, src_r, r["candidate_id"])

    new_candidates.sort(key=_rank)

    # 3. Strict licence, attribution, biological-observation & dedup gates.
    to_download: list[dict[str, str]] = []
    planned_by_sp: Counter[str] = Counter(existing_by_sp)
    for row in new_candidates:
        if row["licence_status"] != "approved" or row["licence_normalized"] not in APPROVED_LICENCES:
            row["download_status"] = "excluded"
            row["exclusion_or_error_reason"] = f"licence_{row['licence_status']}:{row['licence_normalized']}"
            continue
        if row["licence_normalized"] in {"CC-BY", "CC-BY-SA"} and row["attribution_status"] == "missing_required":
            row["download_status"] = "excluded"
            row["exclusion_or_error_reason"] = "missing_required_attribution"
            continue
        ok_url, url_reason = _is_valid_audio_url(row["audio_url"])
        if not ok_url:
            row["download_status"] = "excluded"
            row["exclusion_or_error_reason"] = url_reason
            continue
        if "xeno-canto.org" in row["audio_url"].lower():
            row["download_status"] = "excluded"
            row["exclusion_or_error_reason"] = "xeno_canto_excluded_by_policy"
            continue

        url_key = _normalize_audio_url_key(row["audio_url"])
        if url_key in seen_urls:
            row["download_status"] = "skipped_duplicate"
            row["exclusion_or_error_reason"] = "duplicate_url"
            continue
        inat_obs = row["external_inat_obs_id"]
        if inat_obs and inat_obs in seen_inat_obs:
            row["download_status"] = "skipped_duplicate"
            row["exclusion_or_error_reason"] = "duplicate_observation_id"
            continue

        # Enforce 50-target cap per species (do not hoard unnecessarily).
        if planned_by_sp[row["species_id"]] >= target_per_species:
            row["download_status"] = "excluded"
            row["exclusion_or_error_reason"] = "meets_or_exceeds_target_50"
            continue

        seen_urls.add(url_key)
        if inat_obs:
            seen_inat_obs[inat_obs] = row["dataset_source"]
        planned_by_sp[row["species_id"]] += 1
        to_download.append(row)

    # Save candidate CSV.
    cand_csv = pm.metadata_dir / "phase3c_audio_candidates.csv"
    with cand_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PHASE3B_HEADERS)
        w.writeheader()
        for r in existing_rows + new_candidates:
            w.writerow({h: r.get(h, "") for h in PHASE3B_HEADERS})

    # 4. Polite concurrent streaming downloads with per-file & total storage caps.
    max_file_bytes = int(max_file_mb * 1024 * 1024)
    max_total_bytes = int(max_total_new_mb * 1024 * 1024)
    storage_lock = threading.Lock()
    hash_lock = threading.Lock()
    new_bytes_used = 0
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
            if new_bytes_used >= max_total_bytes:
                row["download_status"] = "excluded"
                row["exclusion_or_error_reason"] = "exceeds_total_storage_cap"
                return row

        safe_cid = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in row["candidate_id"])
        dest_dir = pm.ensure_within_root(audio_root / row["biological_category"] / row["species_id"])
        existing_matches = list(dest_dir.glob(f"{safe_cid}.*")) if dest_dir.exists() else []
        if existing_matches:
            ef = existing_matches[0]
            ok_aud, det_fmt, dur, dur_src, notes = detect_audio_format_and_duration(ef)
            if ok_aud:
                digest = compute_sha256(ef)
                with hash_lock:
                    seen_sha256[digest] = row["candidate_id"]
                row["detected_format"] = det_fmt
                row["codec_or_header_notes"] = notes
                if dur is not None:
                    row["duration_seconds"] = str(dur)
                    row["duration_source"] = dur_src
                row["file_size_bytes"] = str(ef.stat().st_size)
                row["sha256"] = digest
                row["local_relative_path"] = pm.relative_posix(ef)
                row["download_status"] = "downloaded_valid"
                return row

        part_path = tmp_dir / f"{safe_cid}.part"
        ok_dl, http_code, err_msg = _download_audio_file(
            _get_sess(),
            row["audio_url"],
            part_path,
            timeout=(15.0, 60.0),
            max_file_bytes=max_file_bytes,
            max_retries=2,
        )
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
        "Phase 3C starting: preserved=%d, candidates_discovered=%d, to_download=%d",
        len(existing_rows),
        len(new_candidates),
        len(to_download),
    )
    if to_download:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_worker, r) for r in to_download]
            for idx, fut in enumerate(as_completed(futs), 1):
                fut.result()
                if idx % 15 == 0:
                    logger.info("Phase 3C progress: %d/%d processed (%.1f MB new)", idx, len(to_download), new_bytes_used / (1024 * 1024))

    if tmp_dir.exists() and not any(tmp_dir.iterdir()):
        tmp_dir.rmdir()

    final_rows = existing_rows + new_candidates
    man_path = pm.metadata_dir / "phase3c_audio_manifest.csv"
    with man_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PHASE3B_HEADERS)
        w.writeheader()
        for r in final_rows:
            w.writerow({h: r.get(h, "") for h in PHASE3B_HEADERS})

    excl_path = pm.reports_dir / "phase3c_audio_exclusions.csv"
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

    valid_animal = [
        r for r in final_rows
        if r["record_role"] == "animal_vocalisation" and r["download_status"] in {"downloaded_valid", "existing_preserved"}
    ]
    valid_env = [
        r for r in final_rows
        if r["record_role"] == "environmental_background" and r["download_status"] in {"downloaded_valid", "existing_preserved"}
    ]
    all_valid = valid_animal + valid_env

    coverage_rows: list[dict[str, str]] = []
    below_50: list[str] = []
    zero_audio: list[str] = []
    for sp in ANIMAL_SHORTLIST:
        sci = strip_author_citation(sp["scientific_name"])
        sp_id = make_species_id(sci)
        sp_all = [r for r in final_rows if r["record_role"] == "animal_vocalisation" and r["species_id"] == sp_id]
        sp_val = [r for r in valid_animal if r["species_id"] == sp_id]
        sp_old = sum(1 for r in sp_val if r["origin"].startswith("preserved_"))
        sp_new = sum(1 for r in sp_val if r["origin"] == "new_phase3c")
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

    cov_path = pm.metadata_dir / "phase3c_species_audio_coverage.csv"
    with cov_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COVERAGE_HEADERS)
        w.writeheader()
        w.writerows(coverage_rows)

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
        "schema_version": "3c.audio.1",
        "generated_at_utc": _utc_now_iso(),
        "approved_licence_policy": sorted(APPROVED_LICENCES),
        "xeno_canto_api_used": False,
        "preserved_existing_total": len(existing_rows),
        "new_phase3c_candidates_inspected": len(new_candidates),
        "new_animal_valid_acquired": len([r for r in valid_animal if r["origin"] == "new_phase3c"]),
        "total_animal_valid_distinct": len(valid_animal),
        "environmental_background_valid": len(valid_env),
        "total_all_valid_on_disk": len(all_valid),
        "status_breakdown": dict(Counter(r["download_status"] for r in final_rows)),
        "source_distribution_valid_all": dict(Counter(r["dataset_source"] for r in all_valid)),
        "licence_distribution_valid_all": dict(Counter(r["licence_normalized"] for r in all_valid)),
        "format_distribution_valid_all": dict(Counter(r["detected_format"] for r in all_valid)),
        "duration_stats": dur_stats,
        "total_storage_bytes": total_bytes,
        "total_storage_mb": round(total_bytes / (1024 * 1024), 2),
        "species_without_audio_count": len(zero_audio),
        "species_without_audio": zero_audio,
        "species_below_min_50_count": len(below_50),
        "species_below_min_50": below_50,
        "leads_investigated": {
            "Dryad_10.5061_dryad.866t1g1rh": (
                "EXCLUDED — CC0 1.0, 176 GB Southeast Cameroon rainforest (not India/WG); "
                "Identification CSV returned HTTP 401 without Dryad auth. Not downloaded."
            ),
            "PeaDetect_10.1016_j.dib.2026.113038_Zenodo_18948717": (
                "EXCLUDED — CONFLICTS WITH LICENCE POLICY. Zenodo API metadata lists cc-by-4.0, "
                "HOWEVER Documentation/README.txt Section 5.1 explicitly states CC BY-NC 4.0 and "
                "87% Xeno-Canto CC-BY-NC clips (2,567/2,950). 1.76 GB audio archive NOT downloaded."
            ),
            "Tierstimmenarchiv_via_audioBlast": (
                "USED WITH PER-RECORDING LICENCE VERIFICATION — checked each individual TSA detail page "
                "on suche.tierstimmenarchiv.de before downloading CC BY-SA recordings."
            ),
            "Freesound_API_v2": "EXCLUDED — HTTP 401 (authentication credentials required). Not bypassed.",
            "Zenodo_species_audio_search": "0 records attaching audio files (.wav/.mp3/.flac/.ogg/.m4a) in top 10 hits across 9 target species.",
            "InsectSet459": "Orthoptera & Cicadidae only (excludes our 3 Lepidoptera butterfly species).",
            "Xeno_canto_API": "NOT USED per explicit policy (no API key available).",
        },
        "species_coverage": coverage_rows,
    }

    json_path = pm.reports_dir / "phase3c_audio_expansion_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Phase 3C – Alternative Open Audio Discovery & Acquisition Report",
        "",
        f"Generated: `{report['generated_at_utc']}`",
        "",
        "## Summary",
        "",
        f"- **Existing preserved recordings (Phase 3 + 3B):** {report['preserved_existing_total']} (90 animal + 3 env)",
        f"- **New Phase 3C candidates inspected:** {report['new_phase3c_candidates_inspected']:,}",
        f"- **New valid animal recordings acquired:** **+{report['new_animal_valid_acquired']}**",
        f"- **Total valid distinct animal recordings:** **{report['total_animal_valid_distinct']}**",
        f"- **Environmental background recordings (separate dir):** {report['environmental_background_valid']}",
        f"- **Total valid audio files on disk:** **{report['total_all_valid_on_disk']}**",
        f"- **Total audio storage:** **{report['total_storage_mb']:.2f} MB**",
        f"- **Xeno-canto API used:** **No**",
        f"- **Status breakdown:** `{report['status_breakdown']}`",
        f"- **Sources (all valid):** `{report['source_distribution_valid_all']}`",
        f"- **Licences (all valid):** `{report['licence_distribution_valid_all']}`",
        f"- **Formats (all valid):** `{report['format_distribution_valid_all']}`",
        f"- **Measured durations:** `{dur_stats}`",
        f"- **Species without audio:** {len(zero_audio)} / {len(ANIMAL_SHORTLIST)}",
        f"- **Species below 50-recording minimum:** {len(below_50)} / {len(ANIMAL_SHORTLIST)}",
        "",
        "## Discovery Leads & Alternative Sources Audited",
        "",
    ]
    for lead, note in report["leads_investigated"].items():
        lines.append(f"- **`{lead}`:** {note}")

    lines.extend(
        [
            "",
            "## Per-Species Animal Audio Coverage",
            "",
            "| Category | Scientific Name | Common Name | Inspected | Preserved | New 3C | Total Valid | ≥50 | Formats | MB |",
            "|---|---|---|---:|---:|---:|---:|---|---|---:|",
        ]
    )
    for c in coverage_rows:
        lines.append(
            f"| {c['category']} | *{c['scientific_name']}* | {c['common_name']} | {c['candidates_inspected']} | "
            f"{c['existing_phase3_valid']} | {c['new_phase3b_valid']} | **{c['total_valid_distinct']}** | "
            f"{c['meets_min_50']} | {c['formats']} | {c['total_mb']} |"
        )
    lines.extend(["", "STOP — awaiting instructions before preprocessing, splitting, or application work."])
    md_path = pm.reports_dir / "phase3c_audio_expansion_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_phase3c_acquisition()
    print(
        f"Phase 3C complete: animal_valid={rep['total_animal_valid_distinct']} "
        f"(+{rep['new_animal_valid_acquired']} new), env={rep['environmental_background_valid']}, "
        f"zero={rep['species_without_audio_count']}, below_50={rep['species_below_min_50_count']}, "
        f"storage_mb={rep['total_storage_mb']:.2f}"
    )
