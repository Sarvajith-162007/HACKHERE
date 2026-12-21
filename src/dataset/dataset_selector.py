"""Selective species filtering and per-species image limit manifest generation.

Never downloads images directly; produces an auditable ``download_manifest.csv``
and updates ``species_catalog.csv`` strictly from inspected metadata.
"""

from __future__ import annotations

import csv
import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.dataset.dataset_inspector import MetadataRecord
from src.dataset.taxonomy_mapper import (
    normalize_category,
    normalize_kingdom,
    strip_author_citation,
    validate_taxonomy,
)
from src.utils.logging_config import get_logger
from src.utils.path_manager import load_yaml_config

logger = get_logger("dataset.selector")

DOWNLOAD_MANIFEST_HEADERS: list[str] = [
    "manifest_id",
    "image_id",
    "dataset_source",
    "original_image_id",
    "kingdom",
    "biological_category",
    "species_id",
    "scientific_name",
    "common_name",
    "source_url_or_path",
    "target_relative_path",
    "licence",
    "attribution",
    "width",
    "height",
    "latitude",
    "longitude",
    "location_id",
    "observation_date",
    "collection_or_recording_id",
    "original_observation_id",
    "status",
    "selected_at_utc",
]

SPECIES_CATALOG_HEADERS: list[str] = [
    "species_id",
    "scientific_name",
    "common_name",
    "kingdom",
    "biological_category",
    "taxonomy_status",
    "genus",
    "family",
    "order",
    "class_name",
    "dataset_sources",
    "available_image_count",
    "selected_max_images",
    "downloaded_valid_count",
    "notes",
]

_KNOWN_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class SpeciesRequest:
    """Selection request for a single species identified by scientific name."""

    scientific_name: str
    max_images: int
    common_name: str = ""
    category: str | None = None
    dataset_source: str | None = None
    min_width: int | None = None
    min_height: int | None = None


@dataclass(frozen=True)
class SelectionPreview:
    """Dry-run summary of what a selection plan would acquire before downloading."""

    total_records_considered: int
    total_selected: int
    selected_by_species: dict[str, int]
    selected_by_source: dict[str, int]
    selected_by_licence: dict[str, int]
    skipped_invalid_taxonomy: int
    skipped_unselected_species: int
    skipped_source_filtered: int
    skipped_licence_filtered: int
    skipped_resolution_filtered: int
    skipped_missing_locator: int
    capped_by_limit: dict[str, int]


@dataclass(frozen=True)
class SelectionPlan:
    """Complete selection plan parsed from YAML configuration."""

    dataset_name: str
    kingdom: str
    category: str
    metadata_path: str | None
    species_requests: list[SpeciesRequest]
    require_licence_in: list[str]
    enabled: bool = False


@dataclass
class SelectionResult:
    """Outputs of applying a :class:`SelectionPlan` to inspected metadata records."""

    manifest_rows: list[dict[str, str]]
    catalog_rows: list[dict[str, str]]
    skipped_invalid_taxonomy: int
    skipped_unselected_species: int
    skipped_licence_filtered: int
    skipped_missing_locator: int
    capped_by_limit: dict[str, int]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _infer_extension(locator: str) -> str:
    path_part = locator.split("?", 1)[0].split("#", 1)[0]
    ext = Path(path_part).suffix.lower()
    if ext in _KNOWN_IMAGE_EXTS:
        return ext
    return ".jpg"


def _make_manifest_id(dataset_source: str, original_image_id: str, species_id: str) -> str:
    raw = f"{dataset_source}|{original_image_id}|{species_id}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def load_selection_plans(
    yaml_path: str | Path,
    default_max_images: int = 200,
    hard_max_images: int = 5000,
    include_disabled: bool = False,
) -> list[SelectionPlan]:
    """Load species selection plans from a YAML configuration file."""
    cfg = load_yaml_config(yaml_path)
    raw_selections: list[dict[str, Any]] = cfg.get("selections", []) or []
    cfg_default_max = int(cfg.get("default_max_images", default_max_images))
    plans: list[SelectionPlan] = []

    for entry in raw_selections:
        enabled = bool(entry.get("enabled", False))
        if not enabled and not include_disabled:
            continue

        dataset_name = str(entry["dataset_name"]).strip()
        kingdom = normalize_kingdom(str(entry["kingdom"]))
        category = normalize_category(kingdom, str(entry["category"]))
        metadata_path = entry.get("metadata_path")
        licences = [str(lic).strip().lower() for lic in (entry.get("require_licence_in") or []) if str(lic).strip()]

        species_reqs: list[SpeciesRequest] = []
        for sp in entry.get("species", []) or []:
            sci_raw = str(sp.get("scientific_name", "")).strip()
            if not sci_raw:
                raise ValueError(f"Selection entry for {dataset_name} is missing scientific_name.")
            max_img = int(sp.get("max_images", cfg_default_max))
            if max_img < 0:
                raise ValueError(f"max_images must be >= 0 for {sci_raw}, got {max_img}")
            if max_img > hard_max_images:
                raise ValueError(
                    f"max_images={max_img} for {sci_raw} exceeds hard limit ({hard_max_images}). "
                    "Adjust hard_max_images_per_species in dataset_config.yaml explicitly if intended."
                )
            species_reqs.append(
                SpeciesRequest(
                    scientific_name=strip_author_citation(sci_raw),
                    max_images=max_img,
                    common_name=str(sp.get("common_name", "")).strip(),
                    category=str(sp["category"]).strip() if sp.get("category") else None,
                    dataset_source=str(sp["dataset_source"]).strip() if sp.get("dataset_source") else None,
                    min_width=int(sp["min_width"]) if sp.get("min_width") is not None else None,
                    min_height=int(sp["min_height"]) if sp.get("min_height") is not None else None,
                )
            )

        plans.append(
            SelectionPlan(
                dataset_name=dataset_name,
                kingdom=kingdom,
                category=category,
                metadata_path=str(metadata_path) if metadata_path else None,
                species_requests=species_reqs,
                require_licence_in=licences,
                enabled=enabled,
            )
        )
    return plans


def _normalize_licence(value: str) -> str:
    """Normalize licence token for strict comparison without confusing CC-BY and CC-BY-NC."""
    return (value or "").strip().lower().replace("_", "-").replace(" ", "-")


def select_records(
    records: list[MetadataRecord],
    species_requests: list[SpeciesRequest],
    kingdom: str | None = None,
    default_category: str | None = None,
    require_licence_in: list[str] | None = None,
    random_seed: int = 42,
    hard_max_images: int = 5000,
    starting_indices: dict[str, int] | None = None,
) -> SelectionResult:
    """Filter metadata records strictly by scientific name and apply per-species caps.

    Rules enforced:
    - Exact canonical scientific name matching (never merges unrelated species).
    - Invalid/unidentified taxonomic labels are skipped and counted explicitly.
    - Optional licence allowlist check (case-insensitive substring match for CC variants).
    - Deterministic sampling when available records exceed ``max_images``.
    """
    allowed_licences = {_normalize_licence(lic) for lic in (require_licence_in or []) if lic.strip()}

    request_by_name: dict[str, SpeciesRequest] = {}
    for req in species_requests:
        if req.max_images < 0:
            raise ValueError(f"max_images must be >= 0 for {req.scientific_name}")
        if req.max_images > hard_max_images:
            raise ValueError(
                f"max_images={req.max_images} for {req.scientific_name} exceeds hard limit {hard_max_images}."
            )
        norm = strip_author_citation(req.scientific_name)
        request_by_name[norm.lower()] = SpeciesRequest(
            scientific_name=norm,
            max_images=req.max_images,
            common_name=req.common_name,
            category=req.category,
        )

    grouped: dict[str, list[tuple[MetadataRecord, str, str, str, str]]] = defaultdict(list)
    available_counts: dict[str, int] = defaultdict(int)

    skipped_invalid = 0
    skipped_unselected = 0
    skipped_licence = 0
    skipped_locator = 0

    for rec in records:
        eff_kingdom = kingdom or rec.kingdom
        eff_cat = rec.biological_category or default_category or ""
        tax = validate_taxonomy(rec.scientific_name, eff_kingdom, eff_cat)
        if not tax.is_valid:
            skipped_invalid += 1
            continue

        key = tax.scientific_name.lower()
        if key not in request_by_name:
            skipped_unselected += 1
            continue

        req = request_by_name[key]
        if req.category:
            eff_tax = validate_taxonomy(tax.scientific_name, tax.kingdom, req.category)
            if not eff_tax.is_valid:
                skipped_invalid += 1
                continue
            tax = eff_tax

        available_counts[tax.scientific_name] += 1

        if allowed_licences:
            rec_lic = _normalize_licence(rec.licence)
            if rec_lic not in allowed_licences:
                skipped_licence += 1
                continue

        if not rec.source_url_or_path:
            skipped_locator += 1
            continue

        grouped[tax.scientific_name].append(
            (rec, tax.kingdom, tax.category, tax.species_id, tax.scientific_name)
        )

    rng = random.Random(random_seed)
    timestamp = _utc_now_iso()
    manifest_rows: list[dict[str, str]] = []
    catalog_rows: list[dict[str, str]] = []
    capped_by_limit: dict[str, int] = {}
    indices = dict(starting_indices or {})

    for key in sorted(request_by_name.keys()):
        req = request_by_name[key]
        candidates = grouped.get(req.scientific_name, [])
        avail = available_counts.get(req.scientific_name, 0)

        if len(candidates) > req.max_images:
            # Stable sort before RNG sample so order is reproducible across runs.
            candidates_sorted = sorted(
                candidates,
                key=lambda item: (item[0].dataset_source, item[0].original_image_id),
            )
            selected = rng.sample(candidates_sorted, req.max_images)
            capped_by_limit[req.scientific_name] = len(candidates) - req.max_images
        else:
            selected = sorted(
                candidates,
                key=lambda item: (item[0].dataset_source, item[0].original_image_id),
            )

        sources_used: set[str] = set()
        sp_kingdom = kingdom or ""
        sp_cat = req.category or default_category or ""
        sp_id = ""
        common_name_resolved = req.common_name

        for rec, norm_k, norm_c, norm_sp_id, norm_sci in selected:
            sp_kingdom = norm_k
            sp_cat = norm_c
            sp_id = norm_sp_id
            sources_used.add(rec.dataset_source)
            if not common_name_resolved and rec.common_name:
                common_name_resolved = rec.common_name

            next_idx = indices.get(norm_sp_id, 0) + 1
            indices[norm_sp_id] = next_idx
            ext = _infer_extension(rec.source_url_or_path)
            rel_target = f"datasets/{norm_k}/{norm_c}/{norm_sp_id}/image_{next_idx:06d}{ext}"
            manifest_id = _make_manifest_id(rec.dataset_source, rec.original_image_id, norm_sp_id)

            manifest_rows.append(
                {
                    "manifest_id": manifest_id,
                    "image_id": f"{norm_sp_id}_{next_idx:06d}",
                    "dataset_source": rec.dataset_source,
                    "original_image_id": rec.original_image_id,
                    "kingdom": norm_k,
                    "biological_category": norm_c,
                    "species_id": norm_sp_id,
                    "scientific_name": norm_sci,
                    "common_name": common_name_resolved or rec.common_name,
                    "source_url_or_path": rec.source_url_or_path,
                    "target_relative_path": rel_target,
                    "licence": rec.licence,
                    "attribution": rec.attribution,
                    "width": "" if rec.width is None else str(rec.width),
                    "height": "" if rec.height is None else str(rec.height),
                    "latitude": "" if rec.latitude is None else str(rec.latitude),
                    "longitude": "" if rec.longitude is None else str(rec.longitude),
                    "location_id": rec.location_id,
                    "observation_date": rec.observation_date,
                    "collection_or_recording_id": rec.collection_or_recording_id,
                    "original_observation_id": rec.original_observation_id,
                    "status": "pending",
                    "selected_at_utc": timestamp,
                }
            )

        if not sp_id and sp_kingdom and sp_cat:
            tax = validate_taxonomy(req.scientific_name, sp_kingdom, sp_cat)
            sp_id = tax.species_id

        catalog_rows.append(
            {
                "species_id": sp_id,
                "scientific_name": req.scientific_name,
                "common_name": common_name_resolved,
                "kingdom": sp_kingdom,
                "biological_category": sp_cat,
                "taxonomy_status": "valid" if sp_id else "needs_review",
                "genus": req.scientific_name.split()[0] if req.scientific_name else "",
                "family": "",
                "order": "",
                "class_name": "",
                "dataset_sources": ";".join(sorted(sources_used)),
                "available_image_count": str(avail),
                "selected_max_images": str(req.max_images),
                "downloaded_valid_count": "0",
                "notes": (
                    f"capped={capped_by_limit[req.scientific_name]}"
                    if req.scientific_name in capped_by_limit
                    else ""
                ),
            }
        )

    logger.info(
        "Selection complete: selected=%d rows across %d requested species "
        "(skipped_invalid=%d, skipped_unselected=%d, skipped_licence=%d, skipped_missing_locator=%d)",
        len(manifest_rows),
        len(request_by_name),
        skipped_invalid,
        skipped_unselected,
        skipped_licence,
        skipped_locator,
    )

    return SelectionResult(
        manifest_rows=manifest_rows,
        catalog_rows=catalog_rows,
        skipped_invalid_taxonomy=skipped_invalid,
        skipped_unselected_species=skipped_unselected,
        skipped_licence_filtered=skipped_licence,
        skipped_missing_locator=skipped_locator,
        capped_by_limit=capped_by_limit,
    )


def preview_selection(
    records: list[MetadataRecord],
    species_requests: list[SpeciesRequest],
    kingdom: str | None = None,
    default_category: str | None = None,
    require_licence_in: list[str] | None = None,
    allowed_sources: list[str] | None = None,
    min_width: int | None = None,
    min_height: int | None = None,
    random_seed: int = 42,
    hard_max_images: int = 5000,
) -> SelectionPreview:
    """Preview proposed selective acquisition without writing manifests or downloading files."""
    allowed_src = {s.strip().lower() for s in (allowed_sources or []) if s.strip()}
    allowed_lic = {_normalize_licence(lic) for lic in (require_licence_in or []) if lic.strip()}
    req_by_name = {
        strip_author_citation(r.scientific_name).lower(): r for r in species_requests
    }

    skipped_source = 0
    skipped_res = 0
    skipped_lic = 0
    skipped_invalid = 0
    skipped_unselected = 0
    skipped_missing = 0
    filtered_for_select: list[MetadataRecord] = []

    for rec in records:
        eff_k = kingdom or rec.kingdom
        eff_c = rec.biological_category or default_category or ""
        tax = validate_taxonomy(rec.scientific_name, eff_k, eff_c)
        if not tax.is_valid:
            skipped_invalid += 1
            continue

        req = req_by_name.get(tax.scientific_name.lower())
        if req is None:
            skipped_unselected += 1
            continue

        # Check dataset source filter (global or per-species).
        eff_src_filter = req.dataset_source.strip().lower() if req.dataset_source else None
        rec_src = (rec.dataset_source or "").strip().lower()
        if (allowed_src and rec_src not in allowed_src) or (eff_src_filter and rec_src != eff_src_filter):
            skipped_source += 1
            continue

        # Check licence allowlist before sampling.
        if allowed_lic and _normalize_licence(rec.licence) not in allowed_lic:
            skipped_lic += 1
            continue

        # Check preferred resolution only when dimensions exist in metadata.
        eff_min_w = req.min_width if req.min_width is not None else min_width
        eff_min_h = req.min_height if req.min_height is not None else min_height
        if (eff_min_w is not None and rec.width is not None and rec.width < eff_min_w) or (
            eff_min_h is not None and rec.height is not None and rec.height < eff_min_h
        ):
            skipped_res += 1
            continue

        if not rec.source_url_or_path:
            skipped_missing += 1
            continue

        filtered_for_select.append(rec)

    res = select_records(
        records=filtered_for_select,
        species_requests=species_requests,
        kingdom=kingdom,
        default_category=default_category,
        require_licence_in=None,
        random_seed=random_seed,
        hard_max_images=hard_max_images,
    )

    by_sp: dict[str, int] = defaultdict(int)
    by_src: dict[str, int] = defaultdict(int)
    by_lic: dict[str, int] = defaultdict(int)
    for row in res.manifest_rows:
        by_sp[row["scientific_name"]] += 1
        by_src[row["dataset_source"]] += 1
        by_lic[row["licence"] or "unknown"] += 1

    return SelectionPreview(
        total_records_considered=len(records),
        total_selected=len(res.manifest_rows),
        selected_by_species=dict(sorted(by_sp.items())),
        selected_by_source=dict(sorted(by_src.items())),
        selected_by_licence=dict(sorted(by_lic.items())),
        skipped_invalid_taxonomy=skipped_invalid + res.skipped_invalid_taxonomy,
        skipped_unselected_species=skipped_unselected + res.skipped_unselected_species,
        skipped_source_filtered=skipped_source,
        skipped_licence_filtered=skipped_lic + res.skipped_licence_filtered,
        skipped_resolution_filtered=skipped_res,
        skipped_missing_locator=skipped_missing + res.skipped_missing_locator,
        capped_by_limit=res.capped_by_limit,
    )


def write_download_manifest(
    rows: list[dict[str, str]],
    output_path: Path,
    append: bool = False,
) -> Path:
    """Write or append rows to ``download_manifest.csv`` (deduplicating by ``manifest_id``)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    existing_ids: set[str] = set()
    existing_rows: list[dict[str, str]] = []
    if append and output_path.exists():
        with output_path.open("r", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                existing_rows.append(r)
                if r.get("manifest_id"):
                    existing_ids.add(r["manifest_id"])

    merged = list(existing_rows)
    for row in rows:
        mid = row.get("manifest_id", "")
        if mid and mid in existing_ids:
            continue
        merged.append({h: row.get(h, "") for h in DOWNLOAD_MANIFEST_HEADERS})
        if mid:
            existing_ids.add(mid)

    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=DOWNLOAD_MANIFEST_HEADERS)
        writer.writeheader()
        writer.writerows(merged)
    return output_path


def write_species_catalog(rows: list[dict[str, str]], output_path: Path) -> Path:
    """Write ``species_catalog.csv``."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SPECIES_CATALOG_HEADERS)
        writer.writeheader()
        for row in rows:
            writer.writerow({h: row.get(h, "") for h in SPECIES_CATALOG_HEADERS})
    return output_path
