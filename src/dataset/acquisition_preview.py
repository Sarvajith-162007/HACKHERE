"""Phase 3 – Step 1: Biodiversity image acquisition preview (NO image binary downloads).

Strictly enforces the approved licence policy:
    CC0, CC-BY, CC-BY-SA ONLY.
Excludes CC-BY-NC, CC-BY-NC-SA, CC-BY-NC-ND, CC-BY-ND, missing, and unknown licences.

Checks individual candidate image records from:
- GBIF Occurrence API (https://api.gbif.org/v1/occurrence/search)
- Targeted iNaturalist API (https://api.inaturalist.org/v1/observations)

Uses lightweight HTTP HEAD requests ONLY to check URL accessibility, Content-Type,
and Content-Length. NEVER downloads image bodies or large dataset archives.
"""

from __future__ import annotations

import csv
import json
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from src.dataset.dataset_discovery import (
    WESTERN_GHATS_LAT_MAX,
    WESTERN_GHATS_LAT_MIN,
    WESTERN_GHATS_LON_MAX,
    WESTERN_GHATS_LON_MIN,
    WESTERN_GHATS_WKT,
    MetadataClient,
    classify_geography,
    format_geography_tags,
)
from src.dataset.taxonomy_mapper import make_species_id, strip_author_citation, validate_taxonomy
from src.utils.logging_config import get_logger
from src.utils.path_manager import PathManager

logger = get_logger("dataset.acquisition_preview")

APPROVED_LICENCES: frozenset[str] = frozenset({"CC0", "CC-BY", "CC-BY-SA"})

PHASE3_CANDIDATE_HEADERS: list[str] = [
    "candidate_id",
    "species_id",
    "kingdom",
    "biological_category",
    "scientific_name",
    "common_name",
    "dataset_source",
    "occurrence_or_observation_id",
    "external_inat_obs_id",
    "original_observation_url",
    "basis_of_record",
    "author",
    "original_photo_url",
    "image_url",
    "resolved_image_size",
    "licence_raw",
    "licence_normalized",
    "licence_status",  # "approved" | "disallowed" | "missing"
    "attribution",
    "attribution_source",
    "attribution_status",  # "present" | "recovered" | "not_required_cc0" | "missing_required"
    "width",
    "height",
    "reported_format",
    "geographical_coverage",
    "latitude",
    "longitude",
    "observation_date",
    "duplicate_status",  # "unique" | "duplicate_url" | "duplicate_cross_source_obs"
    "url_check_status",  # "accessible" | "broken" | "head_blocked" | "non_image" | "unchecked"
    "http_status",
    "content_type",
    "content_length_bytes",
    "quality_flags",
    "exclusion_reason",
    "selected_for_preview",  # "yes" | "no"
]

_GENERIC_ATTRIBUTION_TOKENS: frozenset[str] = frozenset(
    {"", "admin", "administrator", "unknown", "none", "null", "n/a", "na", "anonymous", "user", "observer"}
)
_INAT_SIZE_RE = re.compile(r"/(square|small|thumb|medium|large)(\.(?:jpg|jpeg|png|webp|gif))(\?.*)?$", re.IGNORECASE)

_NON_IMAGE_EXTS: frozenset[str] = frozenset(
    {
        ".mp3", ".wav", ".ogg", ".flac", ".m4a",
        ".mp4", ".mov", ".avi", ".webm", ".mkv",
        ".pdf", ".txt", ".csv", ".json", ".xml", ".zip", ".gz",
        ".html", ".htm", ".svg",
    }
)
_INAT_OBS_RE = re.compile(r"inaturalist\.org/observations/(\d+)", re.IGNORECASE)

# Balanced initial shortlist informed by Phase 2 discovery (Western Ghats + India focus).
# Aquatic, reptile, and amphibian candidates are explicitly included and verified live.
DEFAULT_SHORTLIST: list[dict[str, str]] = [
    # Birds (from Phase 2 WG multi-source overlap)
    {"kingdom": "animals", "category": "birds", "scientific_name": "Pavo cristatus", "common_name": "Indian Peafowl"},
    {"kingdom": "animals", "category": "birds", "scientific_name": "Halcyon smyrnensis", "common_name": "White-throated Kingfisher"},
    {"kingdom": "animals", "category": "birds", "scientific_name": "Zosterops palpebrosus", "common_name": "Indian White-eye"},
    # Insects (from Phase 2 WG multi-source overlap)
    {"kingdom": "animals", "category": "insects", "scientific_name": "Jamides celeno", "common_name": "Common Caerulean"},
    {"kingdom": "animals", "category": "insects", "scientific_name": "Leptosia nina", "common_name": "Psyche"},
    {"kingdom": "animals", "category": "insects", "scientific_name": "Neptis hylas", "common_name": "Common Sailor"},
    # Mammals (from Phase 2 WG multi-source overlap)
    {"kingdom": "animals", "category": "mammals", "scientific_name": "Panthera pardus", "common_name": "Leopard"},
    {"kingdom": "animals", "category": "mammals", "scientific_name": "Axis axis", "common_name": "Chital"},
    {"kingdom": "animals", "category": "mammals", "scientific_name": "Macaca radiata", "common_name": "Bonnet Macaque"},
    # Aquatic animals (mandatory Phase 3 discovery — WG/India fish & crustaceans)
    {"kingdom": "animals", "category": "aquatic", "scientific_name": "Oreochromis niloticus", "common_name": "Nile Tilapia"},
    {"kingdom": "animals", "category": "aquatic", "scientific_name": "Ocypode ceratophthalmus", "common_name": "Horned Ghost Crab"},
    {"kingdom": "animals", "category": "aquatic", "scientific_name": "Etroplus suratensis", "common_name": "Pearlspot"},
    # Reptiles (from Phase 2 WG iNaturalist_2021 catalog)
    {"kingdom": "animals", "category": "reptiles", "scientific_name": "Calotes versicolor", "common_name": "Oriental Garden Lizard"},
    {"kingdom": "animals", "category": "reptiles", "scientific_name": "Calotes calotes", "common_name": "Common Green Forest Lizard"},
    {"kingdom": "animals", "category": "reptiles", "scientific_name": "Varanus bengalensis", "common_name": "Bengal Monitor"},
    # Amphibians (from Phase 2 WG catalog + widespread Indian frog)
    {"kingdom": "animals", "category": "amphibians", "scientific_name": "Duttaphrynus melanostictus", "common_name": "Common Indian Toad"},
    {"kingdom": "animals", "category": "amphibians", "scientific_name": "Hoplobatrachus tigerinus", "common_name": "Indian Bullfrog"},
    {"kingdom": "animals", "category": "amphibians", "scientific_name": "Euphlyctis cyanophlyctis", "common_name": "Indian Skipper Frog"},
    # Plants (growth-form categorized; Phase 2 WG overlaps + CC0/CC-BY verified hits)
    {"kingdom": "plants", "category": "trees", "scientific_name": "Mallotus philippensis", "common_name": "Kamala Tree"},
    {"kingdom": "plants", "category": "shrubs", "scientific_name": "Calotropis gigantea", "common_name": "Giant Milkweed"},
    {"kingdom": "plants", "category": "flowers", "scientific_name": "Hibiscus rosa-sinensis", "common_name": "Chinese Hibiscus"},
    {"kingdom": "plants", "category": "herbs", "scientific_name": "Asystasia gangetica", "common_name": "Coromandel"},
]


@dataclass
class CandidateImage:
    """Individual candidate image record evaluated in Phase 3 preview."""

    candidate_id: str
    species_id: str
    kingdom: str
    biological_category: str
    scientific_name: str
    common_name: str
    dataset_source: str
    occurrence_or_observation_id: str
    external_inat_obs_id: str
    basis_of_record: str
    image_url: str
    licence_raw: str
    licence_normalized: str
    licence_status: str
    attribution: str
    original_observation_url: str = ""
    author: str = ""
    original_photo_url: str = ""
    resolved_image_size: str = ""
    attribution_source: str = ""
    attribution_status: str = ""
    width: int | None = None
    height: int | None = None
    reported_format: str = ""
    geographical_coverage: str = "unknown"
    latitude: float | None = None
    longitude: float | None = None
    observation_date: str = ""
    duplicate_status: str = "unique"
    url_check_status: str = "unchecked"
    http_status: str = ""
    content_type: str = ""
    content_length_bytes: int | None = None
    quality_flags: str = ""
    exclusion_reason: str = ""
    selected_for_preview: str = "no"

    def to_csv_row(self) -> dict[str, str]:
        data = asdict(self)
        return {k: "" if data.get(k) is None else str(data.get(k, "")) for k in PHASE3_CANDIDATE_HEADERS}


def resolve_inat_image_url(url: str, target_size: str = "large") -> tuple[str, str]:
    """Resolve iNaturalist CDN photo URL from ``square``/``small``/``thumb`` to ``medium`` or ``large``.

    Only transforms recognized iNaturalist photo host URLs matching ``/<size>.<ext>``.
    Preserves the original URL verbatim if it does not match.
    """
    if target_size not in {"medium", "large"}:
        raise ValueError(f"target_size must be 'medium' or 'large', got {target_size!r}")
    cleaned = (url or "").strip()
    if not cleaned:
        return "", ""
    parsed = urlparse(cleaned)
    host = parsed.netloc.lower()
    if "inaturalist" not in host:
        return cleaned, "original"
    m = _INAT_SIZE_RE.search(cleaned)
    if not m:
        return cleaned, "unknown"
    current_size = m.group(1).lower()
    if current_size in {"medium", "large"} and current_size == target_size:
        return cleaned, target_size
    resolved = _INAT_SIZE_RE.sub(lambda match: f"/{target_size}{match.group(2)}{match.group(3) or ''}", cleaned)
    return resolved, target_size


def _is_meaningful_attribution(value: str | None) -> bool:
    cleaned = (value or "").strip()
    return cleaned.lower() not in _GENERIC_ATTRIBUTION_TOKENS


def recover_gbif_attribution(occ: dict[str, Any], media: dict[str, Any]) -> tuple[str, str, str]:
    """Extract or recover attribution from GBIF media and original occurrence metadata.

    Returns ``(attribution_text, attribution_source, author_name)``.
    Generic placeholders such as ``"admin"`` are rejected unless paired with an
    institution or dataset name.
    """
    media_rh = str(media.get("rightsHolder") or "").strip()
    if _is_meaningful_attribution(media_rh):
        return media_rh, "media.rightsHolder", media_rh

    media_creator = str(media.get("creator") or "").strip()
    if _is_meaningful_attribution(media_creator):
        return media_creator, "media.creator", media_creator

    occ_rh = str(occ.get("rightsHolder") or "").strip()
    if _is_meaningful_attribution(occ_rh):
        return occ_rh, "occ.rightsHolder", occ_rh

    occ_pub = str(occ.get("publisher") or "").strip()
    if _is_meaningful_attribution(occ_pub):
        return occ_pub, "occ.publisher", occ_pub

    # Attempt recovery from original occurrence observer / institution fields.
    recorded_by = str(occ.get("recordedBy") or "").strip()
    inst = str(occ.get("institutionCode") or "").strip()
    coll = str(occ.get("collectionCode") or "").strip()
    ds_name = str(occ.get("datasetName") or "").strip()

    rb_ok = _is_meaningful_attribution(recorded_by)
    inst_label = "/".join(p for p in (inst, coll) if _is_meaningful_attribution(p))
    ds_ok = _is_meaningful_attribution(ds_name)

    if rb_ok and inst_label:
        return f"{recorded_by} ({inst_label})", "occ.recordedBy+institutionCode", recorded_by
    if rb_ok and ds_ok:
        return f"{recorded_by} ({ds_name})", "occ.recordedBy+datasetName", recorded_by
    if rb_ok:
        return recorded_by, "occ.recordedBy", recorded_by
    if inst_label and ds_ok:
        return f"{inst_label} ({ds_name})", "occ.institutionCode+datasetName", inst_label
    if inst_label:
        return inst_label, "occ.institutionCode", inst_label
    if ds_ok:
        return ds_name, "occ.datasetName", ds_name

    return "", "", ""


def evaluate_attribution_policy(
    attribution: str,
    attribution_source: str,
    licence_normalized: str,
) -> str:
    """Apply licence-specific attribution rules.

    - ``CC-BY`` and ``CC-BY-SA`` strictly require meaningful attribution.
    - ``CC0`` (Public Domain) does not legally require attribution.
    """
    has_attr = _is_meaningful_attribution(attribution)
    if has_attr:
        if attribution_source.startswith("occ.recordedBy") or attribution_source.startswith("occ.institutionCode") or attribution_source.startswith("occ.datasetName"):
            return "recovered"
        return "present"
    if licence_normalized == "CC0":
        return "not_required_cc0"
    if licence_normalized in {"CC-BY", "CC-BY-SA"}:
        return "missing_required"
    return "missing"


def normalize_licence(raw_licence: str | None) -> tuple[str, str]:
    """Normalize a raw licence string or CC URL into ``(normalized, status)``.

    Only ``CC0``, ``CC-BY``, and ``CC-BY-SA`` return ``status='approved'``.
    Strictly rejects ``CC-BY-NC*``, ``CC-BY-ND*``, and missing/unknown values.
    """
    text = (raw_licence or "").strip().lower()
    if not text or text in {"unknown", "none", "null", "missing", "all-rights-reserved"}:
        return "missing", "missing"

    # Reject any non-commercial or no-derivatives variant FIRST to prevent false positives.
    if any(tok in text for tok in ("by-nc-nd", "by_nc_nd", "cc-by-nc-nd", "nc-nd")):
        return "CC-BY-NC-ND", "disallowed"
    if any(tok in text for tok in ("by-nc-sa", "by_nc_sa", "cc-by-nc-sa", "nc-sa")):
        return "CC-BY-NC-SA", "disallowed"
    if any(tok in text for tok in ("by-nc", "by_nc", "cc-by-nc", "noncommercial", "non-commercial")):
        return "CC-BY-NC", "disallowed"
    if any(tok in text for tok in ("by-nd", "by_nd", "cc-by-nd", "noderivatives", "no-derivatives")):
        return "CC-BY-ND", "disallowed"

    if any(tok in text for tok in ("publicdomain/zero", "cc0", "cc-0", "cc_0", "public domain dedication")):
        return "CC0", "approved"
    if any(tok in text for tok in ("by-sa", "by_sa", "cc-by-sa", "attribution-sharealike")):
        return "CC-BY-SA", "approved"
    if any(tok in text for tok in ("licenses/by/", "cc_by", "cc-by", "attribution license")) or text == "by":
        return "CC-BY", "approved"

    return text, "disallowed"


def is_valid_image_url(url: str) -> tuple[bool, str]:
    """Check URL syntax and reject obvious non-image file extensions."""
    cleaned = (url or "").strip()
    if not cleaned:
        return False, "missing_url"
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False, "invalid_url_scheme"
    path_lower = parsed.path.lower()
    for ext in _NON_IMAGE_EXTS:
        if path_lower.endswith(ext):
            return False, f"non_image_extension:{ext}"
    return True, "ok"


def _normalize_url_key(url: str) -> str:
    parsed = urlparse((url or "").strip())
    return f"{parsed.netloc.lower()}{parsed.path}".rstrip("/")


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


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def fetch_gbif_candidates_for_species(
    client: MetadataClient,
    species: dict[str, str],
    max_per_species: int = 200,
) -> tuple[list[CandidateImage], dict[str, int]]:
    """Fetch GBIF candidate image records (Western Ghats -> India -> Global fallback).

    Also queries total India/WG StillImage counts (unfiltered vs approved licences)
    so licence rejections are reported truthfully.
    """
    sci = strip_author_citation(species["scientific_name"])
    sp_id = make_species_id(sci)
    stats: dict[str, int] = {
        "gbif_api_total_india_any_licence": 0,
        "gbif_api_total_wg_any_licence": 0,
        "gbif_api_total_approved_india": 0,
        "gbif_candidates_fetched": 0,
    }
    base_url = "https://api.gbif.org/v1/occurrence/search"

    # Unfiltered counts for honest reporting.
    for key, extra in (
        ("gbif_api_total_wg_any_licence", {"country": "IN", "geometry": WESTERN_GHATS_WKT}),
        ("gbif_api_total_india_any_licence", {"country": "IN"}),
    ):
        try:
            data, _ = client.get_json(
                base_url,
                params={"scientificName": sci, "mediaType": "StillImage", "limit": 0, **extra},
                cache_name=f"phase3_gbif/{sp_id}_{key}.json",
            )
            stats[key] = int(data.get("count", 0))
        except Exception as exc:
            logger.warning("GBIF count query failed for %s (%s): %s", sci, key, exc)

    # Fetch approved-licence candidates prioritized WG -> India -> Global.
    candidates: list[CandidateImage] = []
    seen_occ: set[str] = set()
    scopes = [
        ("wg", {"country": "IN", "geometry": WESTERN_GHATS_WKT}),
        ("india", {"country": "IN"}),
        ("global", {}),
    ]
    # GBIF Occurrence Search API accepts CC0_1_0 and CC_BY_4_0 (rejects CC_BY_SA_4_0 with HTTP 400).
    # Client-side normalize_licence() still permits CC0, CC-BY, and CC-BY-SA per policy.
    approved_params = [("license", "CC0_1_0"), ("license", "CC_BY_4_0")]

    for scope_name, extra in scopes:
        if len(candidates) >= max_per_species:
            break
        # requests accepts list of tuples for repeated query keys.
        params: list[tuple[str, Any]] = [
            ("scientificName", sci),
            ("mediaType", "StillImage"),
            ("limit", min(max_per_species, 200)),
            ("offset", 0),
            *approved_params,
        ]
        for k, v in extra.items():
            params.append((k, v))
        try:
            # Use session directly with tuple params so repeated `license` keys are encoded accurately.
            cache_file = client.cache_dir / f"phase3_gbif/{sp_id}_approved_{scope_name}.json"
            if cache_file.exists():
                data = json.loads(cache_file.read_text(encoding="utf-8"))
            else:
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

            if scope_name == "india":
                stats["gbif_api_total_approved_india"] = int(data.get("count", 0))

            for occ in data.get("results", []):
                occ_key = str(occ.get("key") or occ.get("gbifID") or "")
                if not occ_key or occ_key in seen_occ:
                    continue
                seen_occ.add(occ_key)

                occ_lic = str(occ.get("license") or "")
                inat_obs = _extract_inat_obs_id(occ.get("occurrenceID"), occ.get("references"))
                basis = str(occ.get("basisOfRecord") or "")
                lat = occ.get("decimalLatitude")
                lon = occ.get("decimalLongitude")
                geo_tags = classify_geography(str(occ.get("countryCode") or ""), lat, lon)
                obs_date = str(occ.get("eventDate") or "")
                common = str(occ.get("vernacularName") or species.get("common_name") or "").strip()

                for idx, media in enumerate(occ.get("media") or []):
                    mtype = str(media.get("type") or "").strip().lower()
                    if mtype not in {"stillimage", "image", ""}:
                        continue
                    url = str(media.get("identifier") or "").strip()
                    raw_lic = str(media.get("license") or occ_lic).strip()
                    norm_lic, lic_status = normalize_licence(raw_lic)
                    attrib, attrib_src, author = recover_gbif_attribution(occ, media)
                    attrib_status = evaluate_attribution_policy(attrib, attrib_src, norm_lic)
                    occ_url = str(occ.get("references") or "").strip() or (
                        f"https://www.gbif.org/occurrence/{occ_key}" if occ_key else ""
                    )
                    reported_fmt = str(media.get("format") or "").strip()

                    ok_url, url_reason = is_valid_image_url(url)
                    flags: list[str] = []
                    if not ok_url:
                        flags.append(url_reason)
                    if basis.upper() == "PRESERVED_SPECIMEN":
                        flags.append("museum_specimen")
                    if attrib_status == "missing_required":
                        flags.append("missing_required_attribution")
                    elif attrib_status == "recovered":
                        flags.append("attribution_recovered")
                    elif attrib_status == "not_required_cc0":
                        flags.append("cc0_no_attribution_required")

                    candidates.append(
                        CandidateImage(
                            candidate_id=f"gbif_{occ_key}_{idx}",
                            species_id=sp_id,
                            kingdom=species["kingdom"],
                            biological_category=species["category"],
                            scientific_name=sci,
                            common_name=common,
                            dataset_source="GBIF",
                            occurrence_or_observation_id=occ_key,
                            external_inat_obs_id=inat_obs,
                            original_observation_url=occ_url,
                            basis_of_record=basis,
                            author=author,
                            original_photo_url=url,
                            image_url=url,
                            resolved_image_size="original",
                            licence_raw=raw_lic,
                            licence_normalized=norm_lic,
                            licence_status=lic_status,
                            attribution=attrib,
                            attribution_source=attrib_src,
                            attribution_status=attrib_status,
                            reported_format=reported_fmt,
                            geographical_coverage=format_geography_tags(geo_tags),
                            latitude=float(lat) if lat is not None else None,
                            longitude=float(lon) if lon is not None else None,
                            observation_date=obs_date,
                            url_check_status="non_image" if not ok_url else "unchecked",
                            quality_flags=";".join(flags),
                        )
                    )
                    if len(candidates) >= max_per_species:
                        break
                if len(candidates) >= max_per_species:
                    break
        except Exception as exc:
            logger.warning("GBIF fetch failed for %s (%s): %s", sci, scope_name, exc)

    stats["gbif_candidates_fetched"] = len(candidates)
    return candidates, stats


def fetch_inat_candidates_for_species(
    client: MetadataClient,
    species: dict[str, str],
    max_per_species: int = 200,
) -> tuple[list[CandidateImage], dict[str, int]]:
    """Fetch targeted research-grade iNaturalist API photo candidates (NO image downloads).

    Prioritizes Western Ghats -> India -> Global, using ``photo_license=cc0,cc-by,cc-by-sa``.
    Also checks unfiltered total counts for honest licence rejection reporting.
    """
    sci = strip_author_citation(species["scientific_name"])
    sp_id = make_species_id(sci)
    base_url = "https://api.inaturalist.org/v1/observations"
    stats: dict[str, int] = {
        "inat_api_total_wg_any_licence": 0,
        "inat_api_total_global_any_licence": 0,
        "inat_api_total_approved_wg": 0,
        "inat_api_total_approved_global": 0,
        "inat_candidates_fetched": 0,
    }

    wg_box = {
        "swlat": WESTERN_GHATS_LAT_MIN,
        "swlng": WESTERN_GHATS_LON_MIN,
        "nelat": WESTERN_GHATS_LAT_MAX,
        "nelng": WESTERN_GHATS_LON_MAX,
    }

    # Unfiltered counts for honest reporting (per_page=0).
    for key, extra in (
        ("inat_api_total_wg_any_licence", {**wg_box}),
        ("inat_api_total_global_any_licence", {}),
    ):
        try:
            data, _ = client.get_json(
                base_url,
                params={"taxon_name": sci, "quality_grade": "research", "photos": "true", "per_page": 0, **extra},
                cache_name=f"phase3_inat/{sp_id}_{key}.json",
            )
            stats[key] = int(data.get("total_results", 0))
        except Exception as exc:
            logger.warning("iNaturalist count failed for %s (%s): %s", sci, key, exc)

    candidates: list[CandidateImage] = []
    seen_obs: set[str] = set()
    scopes = [
        ("wg", {**wg_box}),
        ("global", {}),
    ]

    for scope_name, extra in scopes:
        if len(candidates) >= max_per_species:
            break
        try:
            data, _ = client.get_json(
                base_url,
                params={
                    "taxon_name": sci,
                    "quality_grade": "research",
                    "photos": "true",
                    "photo_license": "cc0,cc-by,cc-by-sa",
                    "per_page": min(max_per_species, 200),
                    "page": 1,
                    "order_by": "votes",
                    **extra,
                },
                cache_name=f"phase3_inat/{sp_id}_approved_{scope_name}.json",
            )
            if scope_name == "wg":
                stats["inat_api_total_approved_wg"] = int(data.get("total_results", 0))
            else:
                stats["inat_api_total_approved_global"] = int(data.get("total_results", 0))

            for obs in data.get("results", []):
                obs_id = str(obs.get("id") or "")
                if not obs_id or obs_id in seen_obs:
                    continue
                taxon = obs.get("taxon") or {}
                taxon_name = strip_author_citation(str(taxon.get("name") or ""))
                # Strictly reject non-matching species or genus-only records.
                if taxon_name.lower() != sci.lower():
                    continue
                seen_obs.add(obs_id)

                common = str(taxon.get("preferred_common_name") or species.get("common_name") or "").strip()
                lat, lon = _parse_inat_location(obs.get("location"))
                geo_tags = classify_geography(latitude=lat, longitude=lon)
                obs_date = str(obs.get("observed_on") or "")

                # Keep at most 1 photo per observation first to maximize individual diversity.
                obs_uri = str(obs.get("uri") or "").strip() or f"https://www.inaturalist.org/observations/{obs_id}"
                user = obs.get("user") or {}
                author = str(user.get("name") or user.get("login") or "").strip()
                photos = obs.get("photos") or []
                for photo in photos[:1]:
                    raw_lic = str(photo.get("license_code") or "").strip()
                    norm_lic, lic_status = normalize_licence(raw_lic)
                    orig_url = str(photo.get("url") or "").strip()
                    resolved_url, resolved_size = resolve_inat_image_url(orig_url, target_size="large")
                    attrib = str(photo.get("attribution") or "").strip()
                    attrib_src = "photo.attribution" if _is_meaningful_attribution(attrib) else ""
                    if not attrib and author and norm_lic != "CC0":
                        attrib = author
                        attrib_src = "obs.user"
                    attrib_status = evaluate_attribution_policy(attrib, attrib_src, norm_lic)
                    dims = photo.get("original_dimensions") or {}
                    width = dims.get("width")
                    height = dims.get("height")

                    ok_url, url_reason = is_valid_image_url(resolved_url)
                    flags: list[str] = []
                    if not ok_url:
                        flags.append(url_reason)
                    if width is not None and height is not None and (int(width) < 64 or int(height) < 64):
                        flags.append("too_small")
                    if "/square." in resolved_url.lower():
                        flags.append("thumbnail_url")
                    if attrib_status == "missing_required":
                        flags.append("missing_required_attribution")
                    elif attrib_status == "not_required_cc0":
                        flags.append("cc0_no_attribution_required")

                    candidates.append(
                        CandidateImage(
                            candidate_id=f"inat_{obs_id}_{photo.get('id', 0)}",
                            species_id=sp_id,
                            kingdom=species["kingdom"],
                            biological_category=species["category"],
                            scientific_name=sci,
                            common_name=common,
                            dataset_source="iNaturalist_API",
                            occurrence_or_observation_id=obs_id,
                            external_inat_obs_id=obs_id,
                            original_observation_url=obs_uri,
                            basis_of_record="HUMAN_OBSERVATION",
                            author=author,
                            original_photo_url=orig_url,
                            image_url=resolved_url,
                            resolved_image_size=resolved_size,
                            licence_raw=raw_lic,
                            licence_normalized=norm_lic,
                            licence_status=lic_status,
                            attribution=attrib,
                            attribution_source=attrib_src,
                            attribution_status=attrib_status,
                            width=int(width) if width is not None else None,
                            height=int(height) if height is not None else None,
                            geographical_coverage=format_geography_tags(geo_tags),
                            latitude=lat,
                            longitude=lon,
                            observation_date=obs_date,
                            url_check_status="non_image" if not ok_url else "unchecked",
                            quality_flags=";".join(flags),
                        )
                    )
                    if len(candidates) >= max_per_species:
                        break
                if len(candidates) >= max_per_species:
                    break
        except Exception as exc:
            logger.warning("iNaturalist fetch failed for %s (%s): %s", sci, scope_name, exc)

    stats["inat_candidates_fetched"] = len(candidates)
    return candidates, stats


def deduplicate_candidates(candidates: list[CandidateImage]) -> dict[str, int]:
    """Flag exact duplicate URLs and cross-source iNaturalist observation duplicates.

    Does NOT delete records; marks ``duplicate_status`` truthfully.
    """
    seen_urls: dict[str, str] = {}
    seen_inat_obs: dict[str, str] = {}
    dup_url = 0
    dup_cross = 0

    # Sort so direct iNaturalist_API records (with original_dimensions) win over GBIF syndicated copies.
    ordered = sorted(
        candidates,
        key=lambda c: (0 if c.dataset_source == "iNaturalist_API" else 1, c.candidate_id),
    )

    for c in ordered:
        url_key = _normalize_url_key(c.image_url)
        if url_key and url_key in seen_urls:
            c.duplicate_status = "duplicate_url"
            dup_url += 1
            continue
        if c.external_inat_obs_id and c.external_inat_obs_id in seen_inat_obs:
            if seen_inat_obs[c.external_inat_obs_id] != c.dataset_source:
                c.duplicate_status = "duplicate_cross_source_obs"
                dup_cross += 1
                continue
        if url_key:
            seen_urls[url_key] = c.candidate_id
        if c.external_inat_obs_id:
            seen_inat_obs[c.external_inat_obs_id] = c.dataset_source

    return {"duplicate_url": dup_url, "duplicate_cross_source_obs": dup_cross}


def check_url_head(
    url: str,
    timeout_seconds: int = 8,
    user_agent: str = "HACKHERE-Phase3-Preview/0.1 (HEAD metadata check only; no download)",
) -> tuple[str, str, str, int | None]:
    """Verify URL reachability using HTTP HEAD only (never downloads image body)."""
    try:
        resp = requests.head(
            url,
            headers={"User-Agent": user_agent},
            timeout=timeout_seconds,
            allow_redirects=True,
        )
        code = resp.status_code
        ctype = (resp.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        clen_raw = resp.headers.get("Content-Length")
        clen = int(clen_raw) if (clen_raw and clen_raw.isdigit()) else None

        if 200 <= code < 300:
            if ctype and not ctype.startswith("image/"):
                return "non_image", str(code), ctype, clen
            return "accessible", str(code), ctype, clen
        if code in {403, 405, 429}:
            return "head_blocked", str(code), ctype, clen
        return "broken", str(code), ctype, clen
    except requests.RequestException:
        return "broken", "error", "", None


def select_preview_candidates(
    candidates: list[CandidateImage],
    max_per_species: int = 200,
) -> list[CandidateImage]:
    """Mark up to ``max_per_species`` eligible candidates after all review exclusions.

    Excludes:
    - disallowed or missing licences (only CC0, CC-BY, CC-BY-SA permitted)
    - duplicate URLs and cross-source syndicated observations
    - GBIF PRESERVED_SPECIMEN records (preserved separately in phase3_excluded_specimens.csv)
    - CC-BY / CC-BY-SA records missing required meaningful attribution (CC0 allowed without attribution)
    - broken / non-image URLs, too-small dimensions, and square 75x75 thumbnails
    """
    by_sp: dict[str, list[CandidateImage]] = defaultdict(list)
    for c in candidates:
        c.selected_for_preview = "no"
        c.exclusion_reason = ""
        by_sp[c.species_id].append(c)

    selected: list[CandidateImage] = []
    for sp_id in sorted(by_sp.keys()):
        def _priority(c: CandidateImage) -> tuple[int, int, int, str]:
            geo_rank = 0 if "western_ghats" in c.geographical_coverage else (1 if "india" in c.geographical_coverage else 2)
            url_rank = 0 if c.url_check_status == "accessible" else (1 if c.url_check_status == "unchecked" else 2)
            src_rank = 0 if c.dataset_source == "iNaturalist_API" else 1
            return (geo_rank, url_rank, src_rank, c.candidate_id)

        eligible: list[CandidateImage] = []
        for c in by_sp[sp_id]:
            if c.licence_status != "approved":
                c.exclusion_reason = f"licence_{c.licence_status}"
            elif c.duplicate_status != "unique":
                c.exclusion_reason = c.duplicate_status
            elif "PRESERVED_SPECIMEN" in (c.basis_of_record or "").upper():
                c.exclusion_reason = "preserved_specimen"
            elif c.licence_normalized in {"CC-BY", "CC-BY-SA"} and c.attribution_status == "missing_required":
                c.exclusion_reason = "missing_required_attribution"
            elif c.url_check_status in {"broken", "non_image"}:
                c.exclusion_reason = f"url_{c.url_check_status}"
            elif "too_small" in c.quality_flags:
                c.exclusion_reason = "too_small"
            elif "thumbnail_url" in c.quality_flags or "/square." in (c.image_url or "").lower():
                c.exclusion_reason = "thumbnail_url"
            else:
                eligible.append(c)

        eligible.sort(key=_priority)
        for idx, c in enumerate(eligible):
            if idx < max_per_species:
                c.selected_for_preview = "yes"
                selected.append(c)
            else:
                c.exclusion_reason = "exceeds_species_cap"
    return selected


def compute_reconciliation(candidates: list[CandidateImage]) -> dict[str, int]:
    """Compute exact, mutually exclusive licence x duplicate reconciliation counts."""
    cross = Counter((c.licence_status, c.duplicate_status) for c in candidates)
    approved_unique = cross[("approved", "unique")]
    approved_dup_cross = cross[("approved", "duplicate_cross_source_obs")]
    approved_dup_url = cross[("approved", "duplicate_url")]
    approved_total = approved_unique + approved_dup_cross + approved_dup_url

    disallowed_unique = cross[("disallowed", "unique")] + cross[("missing", "unique")]
    disallowed_dup_cross = cross[("disallowed", "duplicate_cross_source_obs")] + cross[("missing", "duplicate_cross_source_obs")]
    disallowed_dup_url = cross[("disallowed", "duplicate_url")] + cross[("missing", "duplicate_url")]
    disallowed_total = disallowed_unique + disallowed_dup_cross + disallowed_dup_url

    assert approved_total - approved_dup_cross - approved_dup_url == approved_unique
    assert approved_total + disallowed_total == len(candidates)

    return {
        "total_fetched": len(candidates),
        "approved_total": approved_total,
        "approved_duplicate_cross_source_obs": approved_dup_cross,
        "approved_duplicate_url": approved_dup_url,
        "approved_unique": approved_unique,
        "disallowed_or_missing_total": disallowed_total,
        "disallowed_or_missing_unique": disallowed_unique,
        "disallowed_or_missing_duplicate_cross_source_obs": disallowed_dup_cross,
        "disallowed_or_missing_duplicate_url": disallowed_dup_url,
        "all_duplicate_cross_source_obs": approved_dup_cross + disallowed_dup_cross,
        "all_duplicate_url": approved_dup_url + disallowed_dup_url,
    }


def run_phase3_preview(
    root_dir: str | Path | None = None,
    shortlist: list[dict[str, str]] | None = None,
    max_per_species: int = 200,
    head_checks_per_species: int = 12,
    head_workers: int = 6,
    perform_head_checks: bool = True,
) -> dict[str, Any]:
    """Build complete Phase 3 acquisition preview CSV, JSON, and Markdown reports."""
    pm = PathManager.from_root(root_dir)
    pm.ensure_core_dirs()
    client = MetadataClient(cache_dir=pm.datasets_dir / "raw_metadata", min_delay_seconds=0.35)
    target_species = shortlist or DEFAULT_SHORTLIST

    all_candidates: list[CandidateImage] = []
    source_stats_by_species: dict[str, dict[str, int]] = {}

    for sp in target_species:
        tax = validate_taxonomy(sp["scientific_name"], sp["kingdom"], sp["category"])
        if not tax.is_valid:
            raise ValueError(f"Invalid shortlist species entry: {sp} -> {tax.reason}")

        gbif_cands, gbif_stats = fetch_gbif_candidates_for_species(client, sp, max_per_species=max_per_species)
        inat_cands, inat_stats = fetch_inat_candidates_for_species(client, sp, max_per_species=max_per_species)
        all_candidates.extend(gbif_cands)
        all_candidates.extend(inat_cands)
        source_stats_by_species[tax.scientific_name] = {**gbif_stats, **inat_stats}

    dup_counts = deduplicate_candidates(all_candidates)

    # Lightweight HTTP HEAD verification on a balanced sample per species (zero image downloads!).
    if perform_head_checks and head_checks_per_species > 0:
        to_check: list[CandidateImage] = []
        by_sp_src: dict[tuple[str, str], list[CandidateImage]] = defaultdict(list)
        for c in all_candidates:
            if (
                c.licence_status == "approved"
                and c.duplicate_status == "unique"
                and "PRESERVED_SPECIMEN" not in (c.basis_of_record or "").upper()
                and c.url_check_status == "unchecked"
            ):
                by_sp_src[(c.species_id, c.dataset_source)].append(c)

        half = max(1, head_checks_per_species // 2)
        for sp_id in sorted({c.species_id for c in all_candidates}):
            gbif_list = by_sp_src.get((sp_id, "GBIF"), [])[:half]
            inat_list = by_sp_src.get((sp_id, "iNaturalist_API"), [])[: (head_checks_per_species - len(gbif_list))]
            to_check.extend(gbif_list + inat_list)

        logger.info("Running HTTP HEAD checks on %d unique approved non-specimen URLs...", len(to_check))
        with ThreadPoolExecutor(max_workers=head_workers) as pool:
            future_map = {pool.submit(check_url_head, c.image_url): c for c in to_check}
            for fut in as_completed(future_map):
                cand = future_map[fut]
                status, code, ctype, clen = fut.result()
                cand.url_check_status = status
                cand.http_status = code
                cand.content_type = ctype
                cand.content_length_bytes = clen

    selected = select_preview_candidates(all_candidates, max_per_species=max_per_species)
    reconciliation = compute_reconciliation(all_candidates)

    # Save excluded PRESERVED_SPECIMEN records separately so metadata is preserved.
    excluded_specimens = [c for c in all_candidates if "PRESERVED_SPECIMEN" in (c.basis_of_record or "").upper()]
    specimens_csv = pm.metadata_dir / "phase3_excluded_specimens.csv"
    with specimens_csv.open("w", encoding="utf-8", newline="") as sfh:
        writer = csv.DictWriter(sfh, fieldnames=PHASE3_CANDIDATE_HEADERS)
        writer.writeheader()
        for c in excluded_specimens:
            writer.writerow(c.to_csv_row())

    # Compute measured average byte size SEPARATELY by source (accurate for large iNat + full-res GBIF).
    sizes_by_source: dict[str, list[int]] = defaultdict(list)
    for c in all_candidates:
        if c.content_length_bytes and c.content_length_bytes > 0 and c.url_check_status == "accessible":
            sizes_by_source[c.dataset_source].append(c.content_length_bytes)

    avg_by_source: dict[str, float] = {
        src: (sum(vals) / len(vals)) for src, vals in sizes_by_source.items() if vals
    }
    selected_by_src = Counter(c.dataset_source for c in selected)
    est_bytes_per_source: dict[str, float] = {}
    for src, cnt in selected_by_src.items():
        if src in avg_by_source:
            est_bytes_per_source[src] = cnt * avg_by_source[src]
    est_total_mb = round(sum(est_bytes_per_source.values()) / (1024 * 1024), 2) if est_bytes_per_source else None

    # Per-species breakdown
    per_species_summary: list[dict[str, Any]] = []
    insufficient_species: list[dict[str, Any]] = []
    for sp in target_species:
        sci = strip_author_citation(sp["scientific_name"])
        sp_cands = [c for c in all_candidates if c.scientific_name == sci]
        sp_selected = [c for c in selected if c.scientific_name == sci]
        sp_approved = [c for c in sp_cands if c.licence_status == "approved" and c.duplicate_status == "unique"]
        sp_head_ok = sum(1 for c in sp_cands if c.url_check_status == "accessible")
        sp_head_checked = sum(1 for c in sp_cands if c.url_check_status in {"accessible", "broken", "head_blocked", "non_image"})
        sp_broken = sum(1 for c in sp_cands if c.url_check_status in {"broken", "non_image"})
        sp_spec_excl = sum(1 for c in sp_cands if c.exclusion_reason == "preserved_specimen")
        sp_attr_excl = sum(1 for c in sp_cands if c.exclusion_reason == "missing_required_attribution")
        sp_src = Counter(c.dataset_source for c in sp_selected)
        sp_lic = Counter(c.licence_normalized for c in sp_selected)
        sp_geo = Counter("western_ghats" if "western_ghats" in c.geographical_coverage else ("india" if "india" in c.geographical_coverage else "global") for c in sp_selected)

        entry = {
            "kingdom": sp["kingdom"],
            "category": sp["category"],
            "scientific_name": sci,
            "common_name": sp["common_name"],
            "target_max": max_per_species,
            "candidates_fetched_total": len(sp_cands),
            "approved_unique_candidates": len(sp_approved),
            "excluded_preserved_specimens": sp_spec_excl,
            "excluded_missing_required_attribution": sp_attr_excl,
            "selected_for_acquisition": len(sp_selected),
            "head_checked": sp_head_checked,
            "head_accessible": sp_head_ok,
            "head_broken_or_non_image": sp_broken,
            "source_distribution": dict(sp_src),
            "licence_distribution": dict(sp_lic),
            "geo_distribution": dict(sp_geo),
            "api_counts": source_stats_by_species.get(sci, {}),
        }
        per_species_summary.append(entry)
        if len(sp_selected) < max_per_species:
            insufficient_species.append(
                {
                    "scientific_name": sci,
                    "category": sp["category"],
                    "selected": len(sp_selected),
                    "target": max_per_species,
                    "shortfall": max_per_species - len(sp_selected),
                }
            )

    overall_src = selected_by_src
    overall_lic = Counter(c.licence_normalized for c in selected)
    overall_geo = Counter(
        "western_ghats" if "western_ghats" in c.geographical_coverage else ("india" if "india" in c.geographical_coverage else "global")
        for c in selected
    )
    overall_url_checks = Counter(c.url_check_status for c in all_candidates)
    overall_attr_status_selected = Counter(c.attribution_status for c in selected)
    overall_attr_status_approved_uniq = Counter(
        c.attribution_status for c in all_candidates if c.licence_status == "approved" and c.duplicate_status == "unique"
    )
    overall_exclusion_reasons = Counter(c.exclusion_reason for c in all_candidates if c.selected_for_preview == "no" and c.exclusion_reason)
    thumbnail_urls = sum(1 for c in selected if "thumbnail_url" in c.quality_flags or "/square." in c.image_url.lower())
    specimen_in_selected = sum(1 for c in selected if "PRESERVED_SPECIMEN" in (c.basis_of_record or "").upper())

    # Save candidate CSV.
    candidate_csv = pm.metadata_dir / "phase3_candidate_images.csv"
    with candidate_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=PHASE3_CANDIDATE_HEADERS)
        writer.writeheader()
        for c in all_candidates:
            writer.writerow(c.to_csv_row())

    payload: dict[str, Any] = {
        "schema_version": "3.2",
        "phase": "3_step_1_preview_corrected",
        "generated_at_utc": _utc_now_iso(),
        "approved_licence_policy": sorted(APPROVED_LICENCES),
        "max_target_per_species": max_per_species,
        "images_downloaded": 0,
        "species_count": len(target_species),
        "reconciliation": reconciliation,
        "total_candidates_fetched": reconciliation["total_fetched"],
        "total_approved_unique_candidates": reconciliation["approved_unique"],
        "total_selected_for_preview": len(selected),
        "duplicates_flagged": {
            "approved_duplicate_url": reconciliation["approved_duplicate_url"],
            "approved_duplicate_cross_source_obs": reconciliation["approved_duplicate_cross_source_obs"],
            "disallowed_duplicate_url": reconciliation["disallowed_or_missing_duplicate_url"],
            "disallowed_duplicate_cross_source_obs": reconciliation["disallowed_or_missing_duplicate_cross_source_obs"],
            "all_duplicate_url": reconciliation["all_duplicate_url"],
            "all_duplicate_cross_source_obs": reconciliation["all_duplicate_cross_source_obs"],
        },
        "excluded_preserved_specimens_total": len(excluded_specimens),
        "excluded_preserved_specimens_csv": str(specimens_csv),
        "exclusion_reasons_all_unselected": dict(overall_exclusion_reasons),
        "attribution_status_selected": dict(overall_attr_status_selected),
        "attribution_status_approved_unique": dict(overall_attr_status_approved_uniq),
        "source_distribution_selected": dict(overall_src),
        "licence_distribution_selected": dict(overall_lic),
        "geography_distribution_selected": dict(overall_geo),
        "url_check_summary_all_candidates": dict(overall_url_checks),
        "quality_concerns": {
            "inat_square_thumbnails_in_selected": thumbnail_urls,
            "preserved_specimens_in_selected": specimen_in_selected,
            "missing_required_attribution_in_selected": sum(1 for c in selected if c.attribution_status == "missing_required"),
            "cc0_no_attribution_required_in_selected": sum(1 for c in selected if c.attribution_status == "not_required_cc0"),
            "missing_dimensions_in_selected": sum(1 for c in selected if c.width is None or c.height is None),
        },
        "storage_estimate": {
            "per_source_head_samples": {src: len(vals) for src, vals in sizes_by_source.items()},
            "per_source_avg_bytes": {src: round(avg, 1) for src, avg in avg_by_source.items()},
            "per_source_estimated_mb": {src: round(b / (1024 * 1024), 2) for src, b in est_bytes_per_source.items()},
            "estimated_total_mb_from_measured_sources": est_total_mb,
            "estimated_total_gb_from_measured_sources": round(est_total_mb / 1024, 2) if est_total_mb is not None else None,
        },
        "insufficient_species_count": len(insufficient_species),
        "insufficient_species": insufficient_species,
        "species_summary": per_species_summary,
    }

    json_path = pm.reports_dir / "phase3_acquisition_preview.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Markdown report
    lines = [
        "# Phase 3 – Step 1: Biodiversity Image Acquisition Preview (Corrected)",
        "",
        f"Generated: `{payload['generated_at_utc']}`",
        "",
        "> **NO image binaries were downloaded in this step.** URL accessibility and file sizes were measured via HTTP `HEAD` only.",
        "",
        "## Approved Settings & Review Corrections Applied",
        "",
        f"- **Permitted licences:** `{', '.join(payload['approved_licence_policy'])}` (strictly excludes `CC-BY-NC*`, `CC-BY-ND*`, missing/unknown)",
        f"- **Target max per species:** `{max_per_species}` (22-species shortlist unchanged)",
        "- **Sources:** GBIF API + targeted iNaturalist REST API (resolved to **`large` 1024px**, zero `square` 75×75 thumbnails)",
        "- **Museum specimens:** All GBIF `PRESERVED_SPECIMEN` records excluded from primary selection and archived separately in `datasets/metadata/phase3_excluded_specimens.csv`",
        "- **Attribution policy:** Recovered from original GBIF occurrence fields (`recordedBy`, `institutionCode`, `datasetName`) where available; `CC-BY`/`CC-BY-SA` without meaningful attribution are excluded; `CC0` remains eligible without attribution",
        "",
        "## Exact Candidate Arithmetic Reconciliation",
        "",
        "| Bucket | Count |",
        "|---|---:|",
        f"| Total candidate records fetched | {reconciliation['total_fetched']:,} |",
        f"| Approved licences total (`CC0` / `CC-BY` / `CC-BY-SA`) | {reconciliation['approved_total']:,} |",
        f"| ↳ Approved cross-source duplicates (GBIF syndicating iNat) | −{reconciliation['approved_duplicate_cross_source_obs']:,} |",
        f"| ↳ Approved exact duplicate URLs | −{reconciliation['approved_duplicate_url']:,} |",
        f"| **= Approved unique candidates** | **{reconciliation['approved_unique']:,}** |",
        f"| Disallowed / missing licence total | {reconciliation['disallowed_or_missing_total']:,} |",
        f"| ↳ Disallowed unique | {reconciliation['disallowed_or_missing_unique']:,} |",
        f"| ↳ Disallowed exact duplicate URLs | {reconciliation['disallowed_or_missing_duplicate_url']:,} |",
        f"| Check: Approved total + Disallowed total | {reconciliation['approved_total'] + reconciliation['disallowed_or_missing_total']:,} |",
        f"| Check: All duplicate URLs (`approved` + `disallowed`) | {reconciliation['all_duplicate_url']:,} ({reconciliation['approved_duplicate_url']} + {reconciliation['disallowed_or_missing_duplicate_url']}) |",
        "",
        "## Portfolio Summary",
        "",
        f"- **Proposed species:** {payload['species_count']} (Birds, Insects, Mammals, Aquatic, Reptiles, Amphibians, Plants)",
        f"- **Selected for preview (capped at {max_per_species}/sp):** **{payload['total_selected_for_preview']:,}**",
        f"- **Excluded `PRESERVED_SPECIMEN` records (archived separately):** {len(excluded_specimens):,}",
        f"- **Attribution status (selected):** `{dict(overall_attr_status_selected)}`",
        f"- **Source distribution (selected):** `{dict(overall_src)}`",
        f"- **Licence distribution (selected):** `{dict(overall_lic)}`",
        f"- **Geography distribution (selected):** `{dict(overall_geo)}`",
        f"- **URL HEAD check summary (all candidates):** `{dict(overall_url_checks)}`",
        f"- **Insufficient species (< {max_per_species} selected):** {len(insufficient_species)} / {len(target_species)}",
        "",
        "## Per-Species Preview Table",
        "",
        "| Kingdom | Category | Scientific Name | Common Name | Fetched | Approved Unique | Excl. Spec. | Excl. Attr. | Selected | HEAD OK / Checked | Sources |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in per_species_summary:
        src_str = ", ".join(f"{k}:{v}" for k, v in sorted(s["source_distribution"].items()))
        lines.append(
            f"| {s['kingdom']} | {s['category']} | *{s['scientific_name']}* | {s['common_name']} | "
            f"{s['candidates_fetched_total']} | {s['approved_unique_candidates']} | "
            f"{s['excluded_preserved_specimens']} | {s['excluded_missing_required_attribution']} | "
            f"**{s['selected_for_acquisition']}** | {s['head_accessible']}/{s['head_checked']} | {src_str} |"
        )

    lines.extend(
        [
            "",
            "## Quality & Licensing Verification",
            "",
            f"- **iNaturalist `square` thumbnails in selected:** **{thumbnail_urls}** (target: 0)",
            f"- **`PRESERVED_SPECIMEN` records in selected:** **{specimen_in_selected}** (target: 0)",
            f"- **`CC-BY` / `CC-BY-SA` missing required attribution in selected:** **{payload['quality_concerns']['missing_required_attribution_in_selected']}** (target: 0)",
            f"- **`CC0` without attribution in selected (legally permitted):** {payload['quality_concerns']['cc0_no_attribution_required_in_selected']}",
            f"- **Missing dimensions in API metadata (GBIF):** {payload['quality_concerns']['missing_dimensions_in_selected']}",
            "",
            "## Per-Source Storage Estimate (Measured via HTTP HEAD)",
            "",
            "| Source | Selected Count | HEAD Samples | Avg Size (KB) | Est. Total (MB) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for src, cnt in sorted(selected_by_src.items()):
        n_samp = len(sizes_by_source.get(src, []))
        avg_kb = f"{avg_by_source[src] / 1024:.1f}" if src in avg_by_source else "n/a"
        est_mb = f"{est_bytes_per_source[src] / (1024 * 1024):.1f}" if src in est_bytes_per_source else "n/a"
        lines.append(f"| `{src}` | {cnt:,} | {n_samp} | {avg_kb} | {est_mb} |")

    lines.extend(
        [
            "",
            f"**Estimated combined download size (measured per-source averages):** "
            f"**{est_total_mb:.2f} MB (~{est_total_mb / 1024:.2f} GB)**"
            if est_total_mb is not None
            else "**Estimated combined download size:** unavailable",
            "",
            "## Next Step",
            "",
            "Awaiting explicit user approval before downloading any images in Phase 3 – Step 2.",
        ]
    )

    md_path = pm.reports_dir / "phase3_acquisition_preview.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return payload


if __name__ == "__main__":
    result = run_phase3_preview()
    print(
        f"Phase 3 preview complete: species={result['species_count']}, "
        f"fetched={result['total_candidates_fetched']}, "
        f"selected={result['total_selected_for_preview']}, "
        f"insufficient={result['insufficient_species_count']}"
    )
