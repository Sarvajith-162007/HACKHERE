"""Stage 6: Controlled Western Ghats Field Audio & Multimodal Acquisition.

Reuses existing Phase 1–5J utilities:
- ``normalize_licence`` / ``APPROVED_LICENCES`` (CC0, CC-BY, CC-BY-SA only)
- ``detect_audio_format_and_duration`` (pure-stdlib header & duration parser)
- ``validate_taxonomy`` / ``make_species_id``
- ``compute_sha256`` / ``compute_dhash_hex``

Stores all Stage 6 assets strictly isolated under ``datasets/phase6/`` without
modifying Stage 1/2 splits, Phase 1–5J manifests, or BirdNET/Perch v2 outputs.
"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from PIL import Image

from src.dataset.acquisition_preview import (
    APPROVED_LICENCES,
    WESTERN_GHATS_LAT_MAX,
    WESTERN_GHATS_LAT_MIN,
    WESTERN_GHATS_LON_MAX,
    WESTERN_GHATS_LON_MIN,
    normalize_licence,
)
from src.dataset.audio_acquisition import detect_audio_format_and_duration
from src.dataset.phase5f_camera_trap_ingest import compute_dhash_hex, compute_sha256
from src.dataset.taxonomy_mapper import make_species_id, validate_taxonomy
from src.utils.logging_config import get_logger
from src.utils.path_manager import PathManager

logger = get_logger("dataset.stage6_wg_acquisition")

USER_AGENT = (
    "HACKHERE-BeyondTheCanopy/0.6 (OOTY HACKS 2026 Stage 6 Western Ghats field acquisition; "
    "CC0/CC-BY/CC-BY-SA only, rate-limited)"
)

MULTIMODAL_OBS_HEADERS: list[str] = [
    "observation_key",
    "dataset_source",
    "source_observation_id",
    "original_observation_url",
    "scientific_name",
    "common_name",
    "species_id",
    "iconic_taxon",
    "latitude",
    "longitude",
    "positional_accuracy_m",
    "observation_date",
    "has_image",
    "has_audio",
    "has_camera_trap",
    "modality_link_basis",
    "image_relative_path",
    "image_sha256",
    "image_width",
    "image_height",
    "image_licence",
    "audio_relative_path",
    "audio_sha256",
    "audio_format",
    "audio_duration_s",
    "audio_sample_rate_hz",
    "audio_licence",
    "attribution",
    "acquired_at_utc",
]


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _load_existing_sha256s(root: Path) -> tuple[set[str], set[str]]:
    img_shas: set[str] = set()
    for r in _read_csv(root / "datasets/metadata/image_records.csv"):
        if r.get("sha256"):
            img_shas.add(r["sha256"].strip().lower())

    aud_shas: set[str] = set()
    for fn in ("phase3_audio_manifest.csv", "phase3b_audio_manifest.csv", "phase3c_audio_manifest.csv"):
        for r in _read_csv(root / "datasets/metadata" / fn):
            if r.get("sha256") and r.get("download_status") in ("downloaded_valid", "skipped_existing_valid"):
                aud_shas.add(r["sha256"].strip().lower())
    return img_shas, aud_shas


def _is_plausible_wg_coord(lat: float | None, lon: float | None) -> bool:
    if lat is None or lon is None:
        return False
    return (WESTERN_GHATS_LAT_MIN <= lat <= WESTERN_GHATS_LAT_MAX) and (
        WESTERN_GHATS_LON_MIN <= lon <= WESTERN_GHATS_LON_MAX
    )


def _iconic_to_category(iconic: str) -> str:
    m = {
        "Aves": "birds",
        "Mammalia": "mammals",
        "Amphibia": "amphibians",
        "Insecta": "insects",
        "Reptilia": "reptiles",
        "Actinopterygii": "aquatic",
    }
    return m.get(iconic, "other_animals")


def _parse_lat_lon(obs: dict[str, Any]) -> tuple[float | None, float | None]:
    loc = obs.get("location") or ""
    if "," not in str(loc):
        return None, None
    try:
        a, b = str(loc).split(",", 1)
        return float(a), float(b)
    except ValueError:
        return None, None


def _download_file(url: str, dest: Path, timeout: int = 30) -> tuple[bool, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout, stream=True)
        if resp.status_code != 200:
            return False, f"http_{resp.status_code}"
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    fh.write(chunk)
        tmp.replace(dest)
        return True, "ok"
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        return False, f"{type(exc).__name__}:{exc}"


def validate_image_file(path: Path, min_side: int = 64) -> tuple[bool, int, int, str]:
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            w, h = im.size
            fmt = im.format or ""
        if min(w, h) < min_side:
            return False, w, h, f"below_min_side:{min(w,h)}<{min_side}"
        return True, w, h, fmt
    except Exception as exc:
        return False, 0, 0, f"invalid_image:{type(exc).__name__}"


def fetch_inat_wg_candidates(
    max_per_query: int = 35,
) -> list[dict[str, Any]]:
    """Fetch metadata-only Western Ghats research-grade CC0/CC-BY/CC-BY-SA candidates."""
    queries = [
        {"iconic_taxa": "Amphibia", "sounds": "true", "sound_license": "cc0,cc-by,cc-by-sa"},
        {"iconic_taxa": "Mammalia", "sounds": "true", "sound_license": "cc0,cc-by,cc-by-sa"},
        {"iconic_taxa": "Insecta", "sounds": "true", "sound_license": "cc0,cc-by,cc-by-sa"},
        {
            "sounds": "true",
            "photos": "true",
            "sound_license": "cc0,cc-by,cc-by-sa",
            "photo_license": "cc0,cc-by,cc-by-sa",
        },
    ]
    by_obs_id: dict[int, dict[str, Any]] = {}
    for q in queries:
        params = {
            "swlat": WESTERN_GHATS_LAT_MIN,
            "swlng": WESTERN_GHATS_LON_MIN,
            "nelat": WESTERN_GHATS_LAT_MAX,
            "nelng": WESTERN_GHATS_LON_MAX,
            "quality_grade": "research",
            "per_page": min(max_per_query, 50),
            **q,
        }
        try:
            resp = requests.get(
                "https://api.inaturalist.org/v1/observations",
                params=params,
                headers={"User-Agent": USER_AGENT},
                timeout=25,
            )
            if resp.status_code == 200:
                for obs in resp.json().get("results", []):
                    oid = obs.get("id")
                    if oid and oid not in by_obs_id:
                        by_obs_id[oid] = obs
        except Exception as exc:
            logger.warning("iNaturalist query failed (%s): %s", q, exc)
        time.sleep(0.25)
    return list(by_obs_id.values())


def run_stage6_acquisition(
    root_dir: str | Path | None = None,
    max_new_observations: int = 80,
) -> dict[str, Any]:
    """Acquire, validate, deduplicate, and link Western Ghats audio & multimodal records."""
    pm = PathManager.from_root(root_dir)
    p6_dir = pm.datasets_dir / "phase6"
    aud_dir = p6_dir / "audio"
    img_dir = p6_dir / "images"
    aud_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    existing_img_shas, existing_aud_shas = _load_existing_sha256s(pm.root)
    candidates = fetch_inat_wg_candidates(max_per_query=35)

    obs_records: list[dict[str, Any]] = []
    rejections: list[dict[str, str]] = []
    seen_new_aud_shas: set[str] = set()
    seen_new_img_shas: set[str] = set()
    dhash_map: dict[str, str] = {}
    near_dup_pairs = 0
    stats = Counter()

    for obs in candidates:
        if len(obs_records) >= max_new_observations:
            break

        oid = str(obs.get("id", ""))
        tx = obs.get("taxon") or {}
        sci_name = (tx.get("name") or "").strip()
        iconic = (tx.get("iconic_taxon_name") or "").strip()
        cat = _iconic_to_category(iconic)
        tax = validate_taxonomy(sci_name, "animals", cat)
        if not tax.is_valid:
            rejections.append({"obs_id": oid, "reason": f"invalid_taxonomy:{tax.reason}"})
            stats["rejected_taxonomy"] += 1
            continue

        lat, lon = _parse_lat_lon(obs)
        if not _is_plausible_wg_coord(lat, lon):
            rejections.append({"obs_id": oid, "reason": "implausible_or_missing_wg_coords"})
            stats["rejected_coords"] += 1
            continue

        sounds = obs.get("sounds") or []
        photos = obs.get("photos") or []
        if not sounds:
            continue

        # Pick first approved-licence sound
        chosen_sound = None
        sound_lic = ""
        for s in sounds:
            norm_lic, lic_st = normalize_licence(s.get("license_code"))
            if lic_st == "approved" and norm_lic in APPROVED_LICENCES and s.get("file_url"):
                chosen_sound = s
                sound_lic = norm_lic
                break
        if chosen_sound is None:
            rejections.append({"obs_id": oid, "reason": "no_approved_licence_sound"})
            stats["rejected_licence"] += 1
            continue

        # Pick optional approved-licence photo from the SAME observation
        chosen_photo = None
        photo_lic = ""
        for ph in photos:
            norm_lic, lic_st = normalize_licence(ph.get("license_code"))
            if lic_st == "approved" and norm_lic in APPROVED_LICENCES and ph.get("url"):
                chosen_photo = ph
                photo_lic = norm_lic
                break

        user_info = obs.get("user") or {}
        author = (user_info.get("name") or user_info.get("login") or "").strip() or "iNaturalist contributor"
        sp_id = tax.species_id or make_species_id(tax.scientific_name)

        # Download & validate audio
        s_url = str(chosen_sound["file_url"])
        s_ext = Path(urlparse(s_url).path).suffix.lower() or ".mp3"
        aud_dest = aud_dir / cat / sp_id / f"inat_snd_{oid}_{chosen_sound.get('id', '0')}{s_ext}"
        ok_dl, dl_msg = _download_file(s_url, aud_dest)
        if not ok_dl:
            rejections.append({"obs_id": oid, "reason": f"audio_download_failed:{dl_msg}"})
            stats["audio_download_failed"] += 1
            continue

        ok_aud, det_fmt, dur_s, _dur_src, aud_notes = detect_audio_format_and_duration(aud_dest)
        if not ok_aud:
            aud_dest.unlink(missing_ok=True)
            rejections.append({"obs_id": oid, "reason": f"invalid_audio:{aud_notes}"})
            stats["invalid_audio"] += 1
            continue

        aud_sha = compute_sha256(aud_dest)
        if aud_sha in existing_aud_shas or aud_sha in seen_new_aud_shas:
            aud_dest.unlink(missing_ok=True)
            stats["duplicate_audio_skipped"] += 1
            continue
        seen_new_aud_shas.add(aud_sha)

        # Optionally download & validate photo from the SAME observation
        img_rel = ""
        img_sha = ""
        img_w = ""
        img_h = ""
        has_img = False
        if chosen_photo is not None:
            p_url = str(chosen_photo["url"]).replace("square.", "large.")
            p_ext = Path(urlparse(p_url).path).suffix.lower() or ".jpg"
            img_dest = img_dir / cat / sp_id / f"inat_img_{oid}_{chosen_photo.get('id', '0')}{p_ext}"
            ok_pdl, _ = _download_file(p_url, img_dest)
            if ok_pdl:
                ok_img, w, h, _fmt = validate_image_file(img_dest)
                if ok_img:
                    cand_sha = compute_sha256(img_dest)
                    if cand_sha in existing_img_shas or cand_sha in seen_new_img_shas:
                        img_dest.unlink(missing_ok=True)
                        stats["duplicate_image_skipped"] += 1
                    else:
                        seen_new_img_shas.add(cand_sha)
                        dh = compute_dhash_hex(img_dest)
                        if dh:
                            for prev_dh in dhash_map.values():
                                if (int(dh, 16) ^ int(prev_dh, 16)).bit_count() <= 4:
                                    near_dup_pairs += 1
                            dhash_map[oid] = dh
                        has_img = True
                        img_rel = pm.relative_posix(img_dest)
                        img_sha = cand_sha
                        img_w = str(w)
                        img_h = str(h)
                else:
                    img_dest.unlink(missing_ok=True)
                    stats["invalid_image"] += 1

        now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        obs_records.append(
            {
                "observation_key": f"inat_{oid}",
                "dataset_source": "iNaturalist_Stage6_WG",
                "source_observation_id": oid,
                "original_observation_url": obs.get("uri") or f"https://www.inaturalist.org/observations/{oid}",
                "scientific_name": tax.scientific_name,
                "common_name": (tx.get("preferred_common_name") or "").strip(),
                "species_id": sp_id,
                "iconic_taxon": iconic,
                "latitude": f"{lat:.6f}",
                "longitude": f"{lon:.6f}",
                "positional_accuracy_m": str(obs.get("positional_accuracy") or ""),
                "observation_date": (obs.get("time_observed_at") or obs.get("observed_on") or "").strip(),
                "has_image": str(has_img),
                "has_audio": "True",
                "has_camera_trap": "False",
                "modality_link_basis": "shared_inat_observation_id" if has_img else "single_modality_audio_only",
                "image_relative_path": img_rel,
                "image_sha256": img_sha,
                "image_width": img_w,
                "image_height": img_h,
                "image_licence": photo_lic if has_img else "",
                "audio_relative_path": pm.relative_posix(aud_dest),
                "audio_sha256": aud_sha,
                "audio_format": det_fmt,
                "audio_duration_s": str(dur_s if dur_s is not None else ""),
                "audio_sample_rate_hz": "",
                "audio_licence": sound_lic,
                "attribution": f"{author} (iNaturalist obs {oid})",
                "acquired_at_utc": now_iso,
            }
        )
        time.sleep(0.15)

    # Persist Stage 6 multimodal observation manifest (CSV + JSONL)
    mm_csv = p6_dir / "multimodal_observations.csv"
    with mm_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MULTIMODAL_OBS_HEADERS)
        w.writeheader()
        w.writerows(obs_records)

    mm_jsonl = p6_dir / "multimodal_observations.jsonl"
    mm_jsonl.write_text("\n".join(json.dumps(r) for r in obs_records) + ("\n" if obs_records else ""), encoding="utf-8")

    # Build comparison summary vs Stage 1 baseline
    paired_new = sum(1 for r in obs_records if r["has_image"] == "True" and r["has_audio"] == "True")
    new_audio_by_taxon = Counter(r["iconic_taxon"] for r in obs_records)
    new_species = sorted({r["scientific_name"] for r in obs_records})
    lic_counts = Counter(r["audio_licence"] for r in obs_records)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "candidates_inspected": len(candidates),
        "stage6_acquired_observations": len(obs_records),
        "stage6_audio_added": len(obs_records),
        "stage6_images_added": sum(1 for r in obs_records if r["has_image"] == "True"),
        "stage6_paired_multimodal_added": paired_new,
        "total_paired_multimodal_corpus": 1 + paired_new,
        "baseline_audio_originals": 106,
        "expanded_audio_originals": 106 + len(obs_records),
        "baseline_general_images": 4245,
        "expanded_general_images": 4245 + sum(1 for r in obs_records if r["has_image"] == "True"),
        "new_audio_by_taxon": dict(new_audio_by_taxon),
        "unique_species_in_stage6": len(new_species),
        "species_list": new_species,
        "audio_licence_distribution": dict(lic_counts),
        "near_duplicate_image_pairs_flagged": near_dup_pairs,
        "validation_and_skip_stats": dict(stats),
        "rejections_count": len(rejections),
        "indian_camera_trap_binaries_status": (
            "0 legally reusable (CC0/CC-BY/CC-BY-SA) unauthenticated Indian/WG camera-trap JPEG binaries "
            "available: Poomale is metadata-only, GBIF IN MACHINE_OBSERVATION CC0/BY returns Smithsonian "
            "museum specimens or Xeno-canto NC spectrograms, LILA is CDLA-Permissive-1.0, WII is CC-BY-NC."
        ),
        "stage1_and_stage2_splits_untouched": True,
    }
    (pm.reports_dir / "stage6_coverage_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# Stage 6 — Western Ghats Field Data Expansion & Coverage Report",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Stage 6 Observations Acquired:** `{report['stage6_acquired_observations']}` (all Western Ghats `8.0–21.5°N, 72.5–77.5°E`)",
        f"- **Audio Originals:** `106` (Stage 1) → **`{report['expanded_audio_originals']}`** (`+{report['stage6_audio_added']}`)",
        f"- **General Biodiversity Images:** `4,245` (Stage 1) → **`{report['expanded_general_images']}`** (`+{report['stage6_images_added']}`)",
        f"- **Verified Paired Multimodal (Image + Audio, same obs ID):** `1` (Stage 1) → **`{report['total_paired_multimodal_corpus']}`** (`+{report['stage6_paired_multimodal_added']}`)",
        f"- **Unique Species in Stage 6 Batch:** `{report['unique_species_in_stage6']}`",
        "",
        "## Stage 6 Audio Added by Taxonomic Group",
        "",
        "| Iconic Taxon | Recordings Added |",
        "| :--- | ---: |",
    ]
    for k, v in sorted(new_audio_by_taxon.items()):
        md.append(f"| {k} | {v} |")
    md.extend(
        [
            "",
            "## Indian Camera-Trap Image Audit (Phase C)",
            f"- {report['indian_camera_trap_binaries_status']}",
        ]
    )
    (pm.reports_dir / "stage6_coverage_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report
