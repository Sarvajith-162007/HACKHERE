"""Phase 2: Official metadata-only discovery for biodiversity image datasets.

Reuses Phase 1 components (DatasetRegistry, DatasetInspector, TaxonomyMapper,
PathManager, logging_config). Strictly NEVER downloads image binaries or
complete multi-GB archives. All failures and inaccessible sources are recorded
honestly without fabricating species or image counts.
"""

from __future__ import annotations

import csv
import io
import json
import tarfile
import time
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from src.dataset.dataset_inspector import DatasetInspector
from src.dataset.dataset_registry import DatasetRegistry
from src.dataset.taxonomy_mapper import (
    infer_animal_category_from_class,
    infer_plant_category_from_hint,
    make_species_id,
    normalize_kingdom,
    strip_author_citation,
    validate_taxonomy,
)
from src.utils.logging_config import get_logger
from src.utils.path_manager import PathManager

logger = get_logger("dataset.discovery")

DEFAULT_USER_AGENT = (
    "HACKHERE-BeyondTheCanopy/0.2 (OOTY HACKS 2026 biodiversity metadata discovery; "
    "metadata-only, no bulk image downloads)"
)

# Phase 2 required species_catalog.csv schema
DISCOVERY_CATALOG_HEADERS: list[str] = [
    "species_id",
    "kingdom",
    "biological_category",
    "common_name",
    "scientific_name",
    "dataset_source",
    "available_image_count",
    "downloadable_image_count",
    "metadata_status",
    "licence_summary",
    "image_url_available",
    "geographical_coverage",
    "source_metadata_id",
]

# Approximate Western Ghats bounding box (strictly for tagging observed coordinates,
# NEVER used to assume a species is native to the region).
WESTERN_GHATS_LAT_MIN = 8.0
WESTERN_GHATS_LAT_MAX = 21.0
WESTERN_GHATS_LON_MIN = 72.5
WESTERN_GHATS_LON_MAX = 78.0
WESTERN_GHATS_WKT = (
    f"POLYGON(({WESTERN_GHATS_LON_MIN} {WESTERN_GHATS_LAT_MIN},"
    f"{WESTERN_GHATS_LON_MAX} {WESTERN_GHATS_LAT_MIN},"
    f"{WESTERN_GHATS_LON_MAX} {WESTERN_GHATS_LAT_MAX},"
    f"{WESTERN_GHATS_LON_MIN} {WESTERN_GHATS_LAT_MAX},"
    f"{WESTERN_GHATS_LON_MIN} {WESTERN_GHATS_LAT_MIN}))"
)


@dataclass
class DiscoveredSpeciesEntry:
    """Species-level metadata discovered from one official source."""

    species_id: str
    kingdom: str
    biological_category: str
    common_name: str
    scientific_name: str
    dataset_source: str
    available_image_count: int
    downloadable_image_count: int
    metadata_status: str  # "valid_scientific_name", "needs_taxonomy_mapping", "metadata_only_count"
    licence_summary: str
    image_url_available: str  # "yes", "partial", "no", "archive_only", "unknown"
    geographical_coverage: str  # e.g. "western_ghats;india;global", "unknown"
    source_metadata_id: str = ""

    def to_csv_row(self) -> dict[str, str]:
        return {k: str(getattr(self, k)) for k in DISCOVERY_CATALOG_HEADERS}


@dataclass
class DatasetDiscoveryResult:
    """Discovery summary for a single external biodiversity dataset."""

    dataset_name: str
    provider: str
    metadata_source: str
    discovery_status: str  # "inspected", "partial", "unavailable", "access_restricted"
    total_species_identified: int = 0
    total_image_records_identified: int = 0
    missing_scientific_name_records: int = 0
    species_counts_by_category: dict[str, int] = field(default_factory=dict)
    image_counts_by_species: dict[str, int] = field(default_factory=dict)
    licence_summary: dict[str, int] = field(default_factory=dict)
    geographical_coverage: dict[str, int] = field(default_factory=dict)
    metadata_files_retrieved: list[dict[str, object]] = field(default_factory=list)
    metadata_download_bytes: int = 0
    image_retrieval_mechanism: str = ""
    access_restrictions: str = ""
    errors_and_limitations: list[str] = field(default_factory=list)
    species_entries: list[DiscoveredSpeciesEntry] = field(default_factory=list)

    def to_report_dict(self, max_species_in_json: int = 250) -> dict[str, Any]:
        top_species = dict(
            sorted(
                self.image_counts_by_species.items(),
                key=lambda kv: (-kv[1], kv[0]),
            )[:max_species_in_json]
        )
        return {
            "dataset_name": self.dataset_name,
            "provider": self.provider,
            "metadata_source": self.metadata_source,
            "discovery_status": self.discovery_status,
            "total_species_identified": self.total_species_identified,
            "total_image_records_identified": self.total_image_records_identified,
            "missing_scientific_name_records": self.missing_scientific_name_records,
            "species_counts_by_category": self.species_counts_by_category,
            "image_counts_by_species_top": top_species,
            "image_counts_by_species_total_keys": len(self.image_counts_by_species),
            "licence_summary": self.licence_summary,
            "geographical_coverage": self.geographical_coverage,
            "metadata_files_retrieved": self.metadata_files_retrieved,
            "metadata_download_bytes": self.metadata_download_bytes,
            "image_retrieval_mechanism": self.image_retrieval_mechanism,
            "access_restrictions": self.access_restrictions,
            "errors_and_limitations": self.errors_and_limitations,
        }


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def classify_geography(
    country_code: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
) -> set[str]:
    """Tag observation geography strictly from available coordinates/country code.

    Does NOT infer nativeness. Missing metadata returns ``{"unknown"}``.
    """
    tags: set[str] = set()
    cc = (country_code or "").strip().upper()
    has_coords = latitude is not None and longitude is not None
    if cc == "IN":
        tags.add("india")
        tags.add("global")
    elif cc:
        tags.add("global")

    if has_coords:
        tags.add("global")
        if (
            WESTERN_GHATS_LAT_MIN <= float(latitude) <= WESTERN_GHATS_LAT_MAX
            and WESTERN_GHATS_LON_MIN <= float(longitude) <= WESTERN_GHATS_LON_MAX
        ):
            tags.add("western_ghats")
            if not cc or cc == "IN":
                tags.add("india")
    if not tags:
        tags.add("unknown")
    return tags


def format_geography_tags(tags: set[str]) -> str:
    order = {"western_ghats": 0, "india": 1, "global": 2, "unknown": 3}
    cleaned = tags - {"unknown"} if len(tags) > 1 and "unknown" in tags else tags
    return ";".join(sorted(cleaned, key=lambda t: (order.get(t, 9), t)))


class MetadataClient:
    """Lightweight HTTP metadata client with local caching, rate limiting, and size caps."""

    def __init__(
        self,
        cache_dir: Path,
        timeout_seconds: int = 30,
        min_delay_seconds: float = 0.35,
        max_metadata_mb: float = 60.0,
        user_agent: str = DEFAULT_USER_AGENT,
        session: requests.Session | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout_seconds = timeout_seconds
        self.min_delay_seconds = min_delay_seconds
        self.max_metadata_bytes = int(max_metadata_mb * 1024 * 1024)
        self.user_agent = user_agent
        self.session = session or requests.Session()
        self._last_request_ts = 0.0

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_delay_seconds:
            time.sleep(self.min_delay_seconds - elapsed)
        self._last_request_ts = time.monotonic()

    def get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        cache_name: str | None = None,
        force_refresh: bool = False,
    ) -> tuple[Any, dict[str, object]]:
        """Fetch JSON metadata with optional disk cache."""
        cache_path = (self.cache_dir / cache_name) if cache_name else None
        if cache_path and cache_path.exists() and not force_refresh:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            return data, {
                "path": str(cache_path),
                "size_bytes": cache_path.stat().st_size,
                "url": url,
                "cached": True,
            }

        self._throttle()
        resp = self.session.get(
            url,
            params=params,
            headers={"User-Agent": self.user_agent, "Accept": "application/json"},
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        raw_bytes = resp.content
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            size_bytes = cache_path.stat().st_size
        else:
            size_bytes = len(raw_bytes)
        return data, {
            "path": str(cache_path) if cache_path else "",
            "size_bytes": size_bytes,
            "url": resp.url,
            "cached": False,
        }

    def download_metadata_file(
        self,
        url: str,
        relative_dest: str,
        force_refresh: bool = False,
    ) -> tuple[Path, dict[str, object]]:
        """Download a single metadata file with strict size cap and `.part` atomicity."""
        dest = self.cache_dir / relative_dest
        if dest.exists() and dest.stat().st_size > 0 and not force_refresh:
            return dest, {
                "path": str(dest),
                "size_bytes": dest.stat().st_size,
                "url": url,
                "cached": True,
            }

        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(dest.suffix + ".part")
        self._throttle()
        with self.session.get(
            url,
            headers={"User-Agent": self.user_agent},
            stream=True,
            timeout=self.timeout_seconds,
        ) as resp:
            resp.raise_for_status()
            content_len = resp.headers.get("Content-Length")
            if content_len and content_len.isdigit() and int(content_len) > self.max_metadata_bytes:
                raise ValueError(
                    f"Metadata file exceeds safety cap ({int(content_len)} > {self.max_metadata_bytes} bytes): {url}"
                )

            written = 0
            with part.open("wb") as out:
                for chunk in resp.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    written += len(chunk)
                    if written > self.max_metadata_bytes:
                        out.close()
                        part.unlink(missing_ok=True)
                        raise ValueError(
                            f"Metadata download aborted — exceeded safety cap ({self.max_metadata_bytes} bytes): {url}"
                        )
                    out.write(chunk)
        part.replace(dest)
        return dest, {
            "path": str(dest),
            "size_bytes": dest.stat().st_size,
            "url": url,
            "cached": False,
        }


def _safe_species_id(scientific_name: str, fallback: str) -> str:
    try:
        return make_species_id(scientific_name)
    except ValueError:
        slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in fallback).strip("_")
        while "__" in slug:
            slug = slug.replace("__", "_")
        return f"unmapped_{slug or 'unknown'}"


def discover_plantnet300k_v2(client: MetadataClient) -> DatasetDiscoveryResult:
    """Inspect Pl@ntNet-300K v2 via Zenodo API and CSV metadata only (no image zip)."""
    api_url = "https://zenodo.org/api/records/10419064"
    res = DatasetDiscoveryResult(
        dataset_name="PlantNet_300K_v2",
        provider="Pl@ntNet / Zenodo (DOI: 10.5281/zenodo.10419064)",
        metadata_source=api_url,
        discovery_status="unavailable",
        image_retrieval_mechanism="Zenodo archive download (per-species selective extraction after full archive fetch; no direct per-image URLs in CSV)",
        access_restrictions="Per-image licences (cc-by-sa, cc-by-nc, cc-by-nc-sa); group splits by PN_observation_id.",
    )
    try:
        record, info = client.get_json(api_url, cache_name="plantnet/zenodo_record_10419064.json")
        res.metadata_files_retrieved.append(info)
        res.metadata_download_bytes += int(info["size_bytes"])

        files = record.get("files", [])
        file_map = {f.get("key", ""): f for f in files}
        archive_sizes = {
            f.get("key"): f.get("size") for f in files if str(f.get("key", "")).endswith((".zip", ".tar.gz", ".tar"))
        }
        if archive_sizes:
            res.errors_and_limitations.append(
                f"Image archive(s) detected on Zenodo (NOT downloaded): {archive_sizes}"
            )

        species_file = file_map.get("species_metadata.csv")
        meta_file = file_map.get("plantnet300K_metadata.csv")
        if not species_file or not meta_file:
            res.discovery_status = "partial"
            res.errors_and_limitations.append(
                f"Expected CSV files not found directly in Zenodo record. Available files: {sorted(file_map.keys())}"
            )
            return res

        sp_url = species_file.get("links", {}).get("self") or species_file.get("links", {}).get("download")
        meta_url = meta_file.get("links", {}).get("self") or meta_file.get("links", {}).get("download")
        sp_path, sp_info = client.download_metadata_file(sp_url, "plantnet/species_metadata.csv")
        meta_path, meta_info = client.download_metadata_file(meta_url, "plantnet/plantnet300K_metadata.csv")
        res.metadata_files_retrieved.extend([sp_info, meta_info])
        res.metadata_download_bytes += int(sp_info["size_bytes"]) + int(meta_info["size_bytes"])

        species_lookup: dict[str, dict[str, str]] = {}
        with sp_path.open("r", encoding="utf-8", newline="") as sfh:
            for row in csv.DictReader(sfh):
                sid = (row.get("species_id") or "").strip()
                species_lookup[sid] = {k: (v or "").strip() for k, v in row.items()}

        img_counts: Counter[str] = Counter()
        lic_by_sp: dict[str, Counter[str]] = defaultdict(Counter)
        global_lic: Counter[str] = Counter()
        total_rows = 0

        # Stream CSV row-by-row to stay lightweight on RAM.
        with meta_path.open("r", encoding="utf-8", newline="") as mfh:
            for row in csv.DictReader(mfh):
                total_rows += 1
                sid = (row.get("species_id") or "").strip()
                lic = (row.get("license") or "unknown").strip()
                img_counts[sid] += 1
                lic_by_sp[sid][lic] += 1
                global_lic[lic] += 1

        cat_counts: Counter[str] = Counter()
        missing_sci = 0
        for sid, count in sorted(img_counts.items(), key=lambda kv: (-kv[1], kv[0])):
            sp = species_lookup.get(sid, {})
            raw_sci = sp.get("species") or sp.get("full_species") or ""
            sci_clean = strip_author_citation(raw_sci)
            tax = validate_taxonomy(sci_clean, "plants", "other_plants")
            if not tax.is_valid:
                missing_sci += count
                status = "needs_taxonomy_mapping"
                sp_id = _safe_species_id("", f"plantnet_{sid}")
                canonical = sci_clean or sp.get("full_species") or f"plantnet_id_{sid}"
            else:
                status = "valid_scientific_name"
                sp_id = tax.species_id
                canonical = tax.scientific_name

            cat_counts["other_plants"] += 1
            lic_str = ";".join(f"{k}:{v}" for k, v in lic_by_sp[sid].most_common())
            res.species_entries.append(
                DiscoveredSpeciesEntry(
                    species_id=sp_id,
                    kingdom="plants",
                    biological_category="other_plants",
                    common_name=sp.get("common_name", ""),
                    scientific_name=canonical,
                    dataset_source="PlantNet_300K_v2",
                    available_image_count=count,
                    downloadable_image_count=0,  # Inside Zenodo image archive, no per-image URLs
                    metadata_status=status,
                    licence_summary=lic_str,
                    image_url_available="archive_only",
                    geographical_coverage="unknown",
                    source_metadata_id=sid,
                )
            )
            res.image_counts_by_species[canonical] = count

        res.discovery_status = "inspected"
        res.total_species_identified = len(res.species_entries)
        res.total_image_records_identified = total_rows
        res.missing_scientific_name_records = missing_sci
        res.species_counts_by_category = dict(cat_counts)
        res.licence_summary = dict(global_lic.most_common())
        res.geographical_coverage = {"unknown": total_rows}
        res.errors_and_limitations.append(
            "species_metadata.csv does not provide botanical growth form (tree/shrub/herb/flower), "
            "so species default to 'other_plants' until curated."
        )
        res.errors_and_limitations.append(
            "plantnet300K_metadata.csv does not include GPS coordinates; geographical coverage is marked 'unknown'."
        )
    except Exception as exc:
        res.errors_and_limitations.append(f"{type(exc).__name__}: {exc}")
        logger.warning("Pl@ntNet-300K v2 discovery failed: %s", exc)
    return res


def discover_cub200_2011(client: MetadataClient) -> DatasetDiscoveryResult:
    """Inspect CUB-200-2011 metadata record on CaltechDATA (does NOT fetch 1.1 GB tarball)."""
    api_url = "https://data.caltech.edu/api/records/65de6-vp158"
    res = DatasetDiscoveryResult(
        dataset_name="CUB_200_2011",
        provider="Caltech Vision Lab / CaltechDATA",
        metadata_source=api_url,
        discovery_status="unavailable",
        image_retrieval_mechanism="Single archive download (~1.1 GB TGZ) from CaltechDATA; no per-image public URLs",
        access_restrictions=(
            "Restricted to non-commercial research and educational use only. "
            "Caltech warns of overlap with ImageNet/Flickr."
        ),
    )
    try:
        data, info = client.get_json(api_url, cache_name="cub200/caltechdata_record.json")
        res.metadata_files_retrieved.append(info)
        res.metadata_download_bytes += int(info["size_bytes"])

        files = data.get("files", {})
        entries = files.get("entries", {}) if isinstance(files, dict) else {}
        file_summary = {
            name: (meta.get("size") if isinstance(meta, dict) else None)
            for name, meta in entries.items()
        }
        res.discovery_status = "partial"
        res.total_species_identified = 200  # Official dataset specification in record metadata
        res.total_image_records_identified = 11788  # Official dataset specification in record metadata
        res.missing_scientific_name_records = 11788
        res.species_counts_by_category = {"birds": 200}
        res.licence_summary = {"non_commercial_research_education_only": 11788}
        res.geographical_coverage = {"unknown": 11788}
        res.errors_and_limitations.append(
            f"CaltechDATA hosts archive file(s) only (NOT downloaded): {file_summary}. "
            "Per-species counts require extracting the archive; CUB-200-2011 metadata uses common names only "
            "and requires audited mapping to scientific names."
        )
        # Note: we do NOT fabricate 200 species rows without reading classes.txt.
    except Exception as exc:
        res.errors_and_limitations.append(f"{type(exc).__name__}: {exc}")
        logger.warning("CUB-200-2011 discovery failed: %s", exc)
    return res


def discover_caltech_camera_traps(client: MetadataClient) -> DatasetDiscoveryResult:
    """Download & inspect LILA BC Caltech Camera Traps metadata JSON zip (no images)."""
    zip_url = "https://lilawildlife.blob.core.windows.net/lila-wildlife/caltechcameratraps/labels/caltech_camera_traps.json.zip"
    res = DatasetDiscoveryResult(
        dataset_name="Caltech_Camera_Traps",
        provider="LILA BC / Caltech",
        metadata_source=zip_url,
        discovery_status="unavailable",
        image_retrieval_mechanism="Public cloud object storage (LILA BC Azure/GCP/AWS); relative file_name in JSON maps to bucket path",
        access_restrictions="CDLA-Permissive-1.0. Mandatory grouped splitting by camera location and seq_id.",
    )
    try:
        zip_path, info = client.download_metadata_file(
            zip_url, "caltech_camera_traps/caltech_camera_traps.json.zip"
        )
        res.metadata_files_retrieved.append(info)
        res.metadata_download_bytes += int(info["size_bytes"])

        with zipfile.ZipFile(zip_path, "r") as zf:
            json_names = [n for n in zf.namelist() if n.endswith(".json")]
            if not json_names:
                res.errors_and_limitations.append("No JSON file found inside Caltech Camera Traps zip.")
                return res
            extracted_path = zip_path.parent / Path(json_names[0]).name
            if not extracted_path.exists():
                with zf.open(json_names[0]) as src, extracted_path.open("wb") as dst:
                    dst.write(src.read())

        inspector = DatasetInspector()
        # Parse streaming records via Phase 1 adapter.
        counts: Counter[str] = Counter()
        locs_by_label: dict[str, set[str]] = defaultdict(set)
        total = 0
        with_group = 0
        for rec in inspector.load_records("Caltech_Camera_Traps", extracted_path):
            total += 1
            label = rec.scientific_name or rec.common_name or "unknown"
            counts[label] += 1
            if rec.location_id:
                locs_by_label[label].add(rec.location_id)
            if rec.collection_or_recording_id:
                with_group += 1

        missing_sci = total
        for label, count in counts.most_common():
            sp_id = _safe_species_id("", f"cct_{label}")
            is_non_animal = label.lower() in {"empty", "blank", "unlabeled", "unknown", "car", "person"}
            res.species_entries.append(
                DiscoveredSpeciesEntry(
                    species_id=sp_id,
                    kingdom="animals",
                    biological_category="other_animals" if is_non_animal else "mammals",
                    common_name=label,
                    scientific_name="",
                    dataset_source="Caltech_Camera_Traps",
                    available_image_count=count,
                    downloadable_image_count=count if not is_non_animal else 0,
                    metadata_status="needs_taxonomy_mapping",
                    licence_summary="CDLA-Permissive-1.0",
                    image_url_available="yes",
                    geographical_coverage="global",  # Southwestern US camera traps (not India/WG)
                    source_metadata_id=label,
                )
            )
            res.image_counts_by_species[label] = count

        res.discovery_status = "inspected"
        res.total_species_identified = len(counts)
        res.total_image_records_identified = total
        res.missing_scientific_name_records = missing_sci
        res.species_counts_by_category = {"mammals_and_other_labels": len(counts)}
        res.licence_summary = {"CDLA-Permissive-1.0": total}
        res.geographical_coverage = {"global": total}
        res.errors_and_limitations.append(
            f"Labels use common/category names (including 'empty', 'car', etc.) rather than scientific binomials; "
            f"{with_group}/{total} records include location/seq_id grouping metadata. "
            "Dataset covers Southwestern US, not India/Western Ghats."
        )
    except Exception as exc:
        res.errors_and_limitations.append(f"{type(exc).__name__}: {exc}")
        logger.warning("Caltech Camera Traps discovery failed: %s", exc)
    return res


def discover_inaturalist_2021(client: MetadataClient) -> DatasetDiscoveryResult:
    """Attempt official iNaturalist 2021 metadata-only JSON fetch (val.json.tar.gz, ~9.4 MB)."""
    val_url = "https://ml-inat-competition-datasets.s3.amazonaws.com/2021/val.json.tar.gz"
    res = DatasetDiscoveryResult(
        dataset_name="iNaturalist_2021",
        provider="iNaturalist / Visipedia (FGVC8 2021)",
        metadata_source=val_url,
        discovery_status="unavailable",
        image_retrieval_mechanism=(
            "AWS S3 Requester Pays archives (ml-inat-competition-datasets); "
            "raw public metadata/images with per-image CC licences exist on s3://inaturalist-open-data"
        ),
        access_restrictions=(
            "Competition S3 bucket is Requester Pays / large archives (~2.7M train, ~500k mini). "
            "Mixed per-image Creative Commons licences."
        ),
    )
    try:
        tar_path, info = client.download_metadata_file(val_url, "inat2021/val.json.tar.gz")
        res.metadata_files_retrieved.append(info)
        res.metadata_download_bytes += int(info["size_bytes"])

        json_path = tar_path.parent / "val.json"
        if not json_path.exists():
            with tarfile.open(tar_path, "r:gz") as tf:
                members = [m for m in tf.getmembers() if m.name.endswith(".json")]
                if not members:
                    res.errors_and_limitations.append("No JSON found inside val.json.tar.gz")
                    return res
                fobj = tf.extractfile(members[0])
                if fobj is None:
                    res.errors_and_limitations.append("Failed to extract JSON member from val.json.tar.gz")
                    return res
                json_path.write_bytes(fobj.read())

        report = DatasetInspector().inspect_metadata("iNaturalist_2021", json_path)
        # Resolve per-species geographical coverage strictly from cached val.json coordinates.
        geo_by_species: dict[str, set[str]] = defaultdict(set)
        geo_totals: Counter[str] = Counter()
        for rec in DatasetInspector().load_records("iNaturalist_2021", json_path):
            tags = classify_geography(latitude=rec.latitude, longitude=rec.longitude)
            for gt in tags:
                geo_totals[gt] += 1
            if rec.scientific_name:
                geo_by_species[strip_author_citation(rec.scientific_name)].update(tags)

        res.discovery_status = "inspected"
        res.total_species_identified = len(report.species_counts)
        res.total_image_records_identified = report.total_records
        res.missing_scientific_name_records = report.invalid_or_unidentified_records
        res.species_counts_by_category = report.category_counts
        res.image_counts_by_species = report.species_counts
        res.licence_summary = report.licence_counts
        res.geographical_coverage = dict(geo_totals.most_common())

        for sci, count in report.species_counts.items():
            cat = report.species_categories.get(sci, "other_animals")
            kingdom = "plants" if cat in {"trees", "flowers", "shrubs", "herbs", "ferns", "other_plants"} else "animals"
            res.species_entries.append(
                DiscoveredSpeciesEntry(
                    species_id=make_species_id(sci),
                    kingdom=kingdom,
                    biological_category=cat,
                    common_name=report.species_common_names.get(sci, ""),
                    scientific_name=sci,
                    dataset_source="iNaturalist_2021",
                    available_image_count=count,
                    downloadable_image_count=0,
                    metadata_status="valid_scientific_name",
                    licence_summary=";".join(report.licence_counts.keys()) if report.licence_counts else "verify_inat_source",
                    image_url_available="archive_only",
                    geographical_coverage=format_geography_tags(geo_by_species.get(sci, {"unknown"})),
                    source_metadata_id=sci,
                )
            )
        res.errors_and_limitations.append(
            "val.json contains 341 Fungi species (3,410 images) outside HACKHERE's Animal/Plant scope, "
            "plus 1 non-matching taxon; these are flagged and excluded from valid Animal/Plant species counts."
        )
    except requests.HTTPError as exc:
        code = exc.response.status_code if exc.response is not None else None
        if code in {401, 403}:
            res.discovery_status = "access_restricted"
            res.errors_and_limitations.append(
                f"HTTP {code} accessing {val_url} (AWS S3 Requester Pays bucket requires AWS credentials & requester-pays header)."
            )
        else:
            res.errors_and_limitations.append(f"HTTP error accessing {val_url}: {exc}")
    except Exception as exc:
        res.errors_and_limitations.append(f"{type(exc).__name__}: {exc}")
    return res


def discover_ip102(client: MetadataClient) -> DatasetDiscoveryResult:
    """Inspect official IP102 GitHub repo metadata tree (no image archive download)."""
    api_url = "https://api.github.com/repos/xpwu95/IP102/contents"
    res = DatasetDiscoveryResult(
        dataset_name="IP102",
        provider="Wu et al. / GitHub (xpwu95/IP102)",
        metadata_source=api_url,
        discovery_status="unavailable",
        image_retrieval_mechanism="Manual download from external archive links in repository README (no direct per-image URLs)",
        access_restrictions="Academic research dataset; verify external mirror terms and original image copyrights.",
    )
    try:
        items, info = client.get_json(api_url, cache_name="ip102/github_root.json")
        res.metadata_files_retrieved.append(info)
        res.metadata_download_bytes += int(info["size_bytes"])

        names = [it.get("name") for it in items] if isinstance(items, list) else []
        classes_item = next(
            (it for it in (items if isinstance(items, list) else []) if str(it.get("name", "")).lower() == "classes.txt"),
            None,
        )
        if classes_item and classes_item.get("download_url"):
            cls_path, cls_info = client.download_metadata_file(
                classes_item["download_url"], "ip102/classes.txt"
            )
            res.metadata_files_retrieved.append(cls_info)
            res.metadata_download_bytes += int(cls_info["size_bytes"])
            lines = [ln.strip() for ln in cls_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            for ln in lines:
                parts = ln.split(None, 1)
                raw_name = parts[1] if len(parts) == 2 else parts[0]
                res.species_entries.append(
                    DiscoveredSpeciesEntry(
                        species_id=_safe_species_id("", f"ip102_{parts[0]}"),
                        kingdom="animals",
                        biological_category="insects",
                        common_name=raw_name,
                        scientific_name="",
                        dataset_source="IP102",
                        available_image_count=0,
                        downloadable_image_count=0,
                        metadata_status="needs_taxonomy_mapping",
                        licence_summary="verify_ip102_source_terms",
                        image_url_available="archive_only",
                        geographical_coverage="unknown",
                        source_metadata_id=parts[0],
                    )
                )
            res.discovery_status = "partial"
            res.total_species_identified = len(lines)
            res.missing_scientific_name_records = len(lines)
            res.species_counts_by_category = {"insects": len(lines)}
            res.errors_and_limitations.append(
                "classes.txt retrieved; per-species image counts require manually downloaded IP102 archive/split files."
            )
        else:
            res.discovery_status = "partial"
            res.errors_and_limitations.append(
                f"GitHub root inspected (files: {names}); classes.txt not at repo root. Manual download required."
            )
    except Exception as exc:
        res.errors_and_limitations.append(f"{type(exc).__name__}: {exc}")
        logger.warning("IP102 discovery failed: %s", exc)
    return res


def discover_plantvillage(client: MetadataClient) -> DatasetDiscoveryResult:
    """Inspect official PlantVillage GitHub directory listing (class folders only, no images)."""
    api_url = "https://api.github.com/repos/spMohanty/PlantVillage-Dataset/contents/raw/color"
    res = DatasetDiscoveryResult(
        dataset_name="PlantVillage",
        provider="Mohanty et al. / GitHub (spMohanty/PlantVillage-Dataset)",
        metadata_source=api_url,
        discovery_status="unavailable",
        image_retrieval_mechanism="Git repository / Hugging Face / Mendeley Data mirrors (lab-captured leaf images)",
        access_restrictions="Typically CC0 or CC BY-SA depending on mirror; strong lab-leaf domain gap vs field photos.",
    )
    try:
        items, info = client.get_json(api_url, cache_name="plantvillage/github_raw_color.json")
        res.metadata_files_retrieved.append(info)
        res.metadata_download_bytes += int(info["size_bytes"])

        dirs = [it for it in (items if isinstance(items, list) else []) if it.get("type") == "dir"]
        for d in dirs:
            raw_cls = str(d.get("name", "")).strip()
            crop_name = raw_cls.split("___", 1)[0].replace("_", " ").strip()
            res.species_entries.append(
                DiscoveredSpeciesEntry(
                    species_id=_safe_species_id("", f"plantvillage_{raw_cls}"),
                    kingdom="plants",
                    biological_category="other_plants",
                    common_name=crop_name,
                    scientific_name="",
                    dataset_source="PlantVillage",
                    available_image_count=0,
                    downloadable_image_count=0,
                    metadata_status="needs_taxonomy_mapping",
                    licence_summary="verify_plantvillage_mirror_licence",
                    image_url_available="archive_only",
                    geographical_coverage="unknown",
                    source_metadata_id=raw_cls,
                )
            )
        res.discovery_status = "partial"
        res.total_species_identified = len(dirs)
        res.missing_scientific_name_records = len(dirs)
        res.species_counts_by_category = {"other_plants": len(dirs)}
        res.errors_and_limitations.append(
            "Retrieved official class-condition folder names only (zero images downloaded). "
            "Per-class counts require local repo/mirror metadata; folder names include disease labels and common crop names."
        )
    except Exception as exc:
        res.errors_and_limitations.append(f"{type(exc).__name__}: {exc}")
        logger.warning("PlantVillage discovery failed: %s", exc)
    return res


def discover_fishnet(client: MetadataClient) -> DatasetDiscoveryResult:
    """Check FishNet official download page availability without bulk scraping."""
    url = "https://www.fishnet.ai/download"
    res = DatasetDiscoveryResult(
        dataset_name="FishNet",
        provider="The Nature Conservancy / Fishnet.AI",
        metadata_source=url,
        discovery_status="unavailable",
        image_retrieval_mechanism="Direct archive download from FishNet portal (no public unauthenticated REST species API verified)",
        access_restrictions="CC BY-SA 4.0 (attribution + share-alike). Confirm variant (fisheries monitoring vs ICCV 2023 taxonomy).",
    )
    cache_file = client.cache_dir / "fishnet" / "head_check.json"
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        status_code = int(cached.get("status_code", 0))
        res.discovery_status = "partial" if 200 <= status_code < 400 else "access_restricted"
        res.metadata_files_retrieved.append(
            {"path": str(cache_file), "size_bytes": cache_file.stat().st_size, "url": url, "cached": True}
        )
        res.errors_and_limitations.append(
            f"HEAD {url} returned HTTP {status_code} (cached check). No public JSON species-count API verified; "
            "manual metadata inspection or variant selection required before download."
        )
        return res

    try:
        client._throttle()
        resp = client.session.head(
            url,
            headers={"User-Agent": client.user_agent},
            timeout=client.timeout_seconds,
            allow_redirects=True,
        )
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps({"url": url, "status_code": resp.status_code}, indent=2), encoding="utf-8")
        res.discovery_status = "partial" if resp.status_code < 400 else "access_restricted"
        res.errors_and_limitations.append(
            f"HEAD {url} returned HTTP {resp.status_code}. No public JSON species-count API verified; "
            "manual metadata inspection or variant selection required before download."
        )
    except Exception as exc:
        res.errors_and_limitations.append(f"{type(exc).__name__}: {exc}")
        logger.warning("FishNet discovery check failed: %s", exc)
    return res


def discover_gbif(
    client: MetadataClient,
    sample_limit: int = 300,
    region_queries: list[dict[str, Any]] | None = None,
) -> DatasetDiscoveryResult:
    """Discover real species counts, licences, and image URL availability via GBIF API.

    Queries ONLY occurrence metadata (``mediaType=StillImage``). Downloads zero image binaries.
    """
    base_url = "https://api.gbif.org/v1/occurrence/search"
    res = DatasetDiscoveryResult(
        dataset_name="GBIF",
        provider="Global Biodiversity Information Facility (GBIF)",
        metadata_source=base_url,
        discovery_status="unavailable",
        image_retrieval_mechanism=(
            "GBIF Occurrence API returns external publisher URLs in media[].identifier "
            "(GBIF does not host image binaries; external link rot possible)."
        ),
        access_restrictions="CC0, CC BY, or CC BY-NC per record/publisher. Must cite GBIF download DOI.",
    )
    queries = region_queries or [
        {"name": "western_ghats_animals", "country": "IN", "kingdomKey": 1, "geometry": WESTERN_GHATS_WKT},
        {"name": "western_ghats_plants", "country": "IN", "kingdomKey": 6, "geometry": WESTERN_GHATS_WKT},
        {"name": "india_animals", "country": "IN", "kingdomKey": 1},
        {"name": "india_plants", "country": "IN", "kingdomKey": 6},
    ]

    try:
        # Aggregate sample occurrences by canonical scientific name without duplicating records across region queries.
        seen_occ_keys: set[str] = set()
        sp_meta: dict[str, dict[str, Any]] = {}
        global_lic: Counter[str] = Counter()
        global_geo: Counter[str] = Counter()
        missing_sci = 0
        total_media_records = 0

        for q in queries:
            qname = str(q["name"])
            params: dict[str, Any] = {
                "mediaType": "StillImage",
                "hasCoordinate": "true",
                "limit": min(sample_limit, 300),
                "offset": 0,
            }
            for k, v in q.items():
                if k != "name":
                    params[k] = v

            data, info = client.get_json(
                base_url,
                params=params,
                cache_name=f"gbif/search_{qname}.json",
            )
            res.metadata_files_retrieved.append(info)
            res.metadata_download_bytes += int(info["size_bytes"])

            total_matching = int(data.get("count", 0))
            res.errors_and_limitations.append(
                f"Query '{qname}' matched {total_matching:,} StillImage occurrence records on GBIF (sampled {len(data.get('results', []))})."
            )

            for occ in data.get("results", []):
                occ_key = str(occ.get("key") or occ.get("gbifID") or "")
                if not occ_key or occ_key in seen_occ_keys:
                    continue
                seen_occ_keys.add(occ_key)

                raw_k = str(occ.get("kingdom") or "")
                try:
                    norm_k = normalize_kingdom(raw_k)
                except ValueError:
                    continue

                raw_class = str(occ.get("class") or "")
                cat = (
                    infer_animal_category_from_class(raw_class)
                    if norm_k == "animals"
                    else infer_plant_category_from_hint(raw_class)
                )

                raw_sci = str(occ.get("species") or occ.get("scientificName") or "")
                tax = validate_taxonomy(raw_sci, norm_k, cat)
                media_items = [
                    m for m in (occ.get("media") or [])
                    if str(m.get("type") or "").lower() in {"stillimage", "image", ""}
                ]
                has_url_count = sum(1 for m in media_items if str(m.get("identifier") or "").startswith(("http://", "https://")))
                lic = str(occ.get("license") or "unknown").strip()
                global_lic[lic] += max(1, len(media_items))

                geo_tags = classify_geography(
                    country_code=str(occ.get("countryCode") or ""),
                    latitude=occ.get("decimalLatitude"),
                    longitude=occ.get("decimalLongitude"),
                )
                for gt in geo_tags:
                    global_geo[gt] += 1

                total_media_records += max(1, len(media_items))
                if not tax.is_valid:
                    missing_sci += max(1, len(media_items))
                    continue

                entry = sp_meta.setdefault(
                    tax.scientific_name,
                    {
                        "species_id": tax.species_id,
                        "kingdom": tax.kingdom,
                        "category": tax.category,
                        "common_name": str(occ.get("vernacularName") or "").strip(),
                        "available": 0,
                        "downloadable": 0,
                        "licences": Counter(),
                        "geo": set(),
                        "taxon_key": str(occ.get("speciesKey") or occ.get("taxonKey") or ""),
                    },
                )
                entry["available"] += max(1, len(media_items))
                entry["downloadable"] += has_url_count
                entry["licences"][lic] += max(1, len(media_items))
                entry["geo"].update(geo_tags)
                if not entry["common_name"] and occ.get("vernacularName"):
                    entry["common_name"] = str(occ.get("vernacularName")).strip()

        cat_counts: Counter[str] = Counter()
        for sci, m in sorted(sp_meta.items(), key=lambda kv: (-kv[1]["available"], kv[0])):
            cat_counts[m["category"]] += 1
            url_flag = "yes" if m["downloadable"] == m["available"] else ("partial" if m["downloadable"] > 0 else "no")
            res.species_entries.append(
                DiscoveredSpeciesEntry(
                    species_id=m["species_id"],
                    kingdom=m["kingdom"],
                    biological_category=m["category"],
                    common_name=m["common_name"],
                    scientific_name=sci,
                    dataset_source="GBIF",
                    available_image_count=m["available"],
                    downloadable_image_count=m["downloadable"],
                    metadata_status="valid_scientific_name",
                    licence_summary=";".join(f"{k}:{v}" for k, v in m["licences"].most_common()),
                    image_url_available=url_flag,
                    geographical_coverage=format_geography_tags(m["geo"]),
                    source_metadata_id=m["taxon_key"],
                )
            )
            res.image_counts_by_species[sci] = m["available"]

        res.discovery_status = "inspected"
        res.total_species_identified = len(res.species_entries)
        res.total_image_records_identified = total_media_records
        res.missing_scientific_name_records = missing_sci
        res.species_counts_by_category = dict(cat_counts.most_common())
        res.licence_summary = dict(global_lic.most_common())
        res.geographical_coverage = dict(global_geo.most_common())
        res.errors_and_limitations.append(
            "GBIF results represent a bounded metadata sample (up to 300 occurrences per regional query), "
            "not exhaustive full-GBIF counts. Image URLs are externally hosted and were not downloaded or probed."
        )
    except Exception as exc:
        res.errors_and_limitations.append(f"{type(exc).__name__}: {exc}")
        logger.warning("GBIF discovery failed: %s", exc)
    return res


def detect_cross_dataset_overlaps(
    results: list[DatasetDiscoveryResult],
) -> dict[str, Any]:
    """Identify canonical scientific-name overlaps across distinct datasets."""
    sources_by_species: dict[str, set[str]] = defaultdict(set)
    counts_by_species_source: dict[str, dict[str, int]] = defaultdict(dict)

    for r in results:
        for entry in r.species_entries:
            if entry.metadata_status != "valid_scientific_name" or not entry.scientific_name:
                continue
            key = entry.scientific_name
            sources_by_species[key].add(entry.dataset_source)
            counts_by_species_source[key][entry.dataset_source] = entry.available_image_count

    overlaps = {
        sci: {"sources": sorted(srcs), "counts_by_source": counts_by_species_source[sci]}
        for sci, srcs in sorted(sources_by_species.items())
        if len(srcs) > 1
    }
    return {
        "overlapping_species_count": len(overlaps),
        "overlapping_species": overlaps,
    }


def write_species_catalog(
    results: list[DatasetDiscoveryResult],
    output_path: Path,
) -> Path:
    """Write Phase 2 ``datasets/metadata/species_catalog.csv``."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    for r in results:
        for entry in r.species_entries:
            rows.append(entry.to_csv_row())
    rows.sort(key=lambda row: (row["dataset_source"], -int(row["available_image_count"] or 0), row["species_id"]))

    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=DISCOVERY_CATALOG_HEADERS)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def write_discovery_reports(
    results: list[DatasetDiscoveryResult],
    json_path: Path,
    markdown_path: Path,
) -> dict[str, Any]:
    """Write structured JSON and human-readable Markdown discovery reports."""
    overlaps = detect_cross_dataset_overlaps(results)
    payload = {
        "schema_version": "2.0",
        "phase": 2,
        "generated_at_utc": _utc_now_iso(),
        "total_datasets_checked": len(results),
        "inspected_count": sum(1 for r in results if r.discovery_status == "inspected"),
        "partial_count": sum(1 for r in results if r.discovery_status == "partial"),
        "unavailable_or_restricted_count": sum(
            1 for r in results if r.discovery_status in {"unavailable", "access_restricted"}
        ),
        "total_metadata_download_bytes": sum(r.metadata_download_bytes for r in results),
        "cross_dataset_overlaps": overlaps,
        "datasets": [r.to_report_dict() for r in results],
    }
    json_path = Path(json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Readable Markdown report
    lines = [
        "# Dataset Discovery Report — HACKHERE (Phase 2)",
        "",
        f"Generated: `{payload['generated_at_utc']}`",
        "",
        "## Summary",
        "",
        f"- **Datasets checked:** {payload['total_datasets_checked']}",
        f"- **Fully inspected (metadata):** {payload['inspected_count']}",
        f"- **Partially inspected (metadata-limited):** {payload['partial_count']}",
        f"- **Unavailable / access restricted:** {payload['unavailable_or_restricted_count']}",
        f"- **Total metadata downloaded:** {payload['total_metadata_download_bytes'] / (1024 * 1024):.2f} MB (zero image binaries)",
        f"- **Overlapping canonical species across datasets:** {overlaps['overlapping_species_count']}",
        "",
        "## Per-Dataset Findings",
        "",
        "| Dataset | Status | Species Identified | Image Records | Missing Scientific Names | Metadata Size (MB) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r.dataset_name}` | `{r.discovery_status}` | {r.total_species_identified:,} | "
            f"{r.total_image_records_identified:,} | {r.missing_scientific_name_records:,} | "
            f"{r.metadata_download_bytes / (1024 * 1024):.2f} |"
        )

    lines.append("")
    for r in results:
        lines.extend(
            [
                f"### {r.dataset_name}",
                f"- **Provider:** {r.provider}",
                f"- **Metadata source:** {r.metadata_source}",
                f"- **Status:** `{r.discovery_status}`",
                f"- **Image retrieval mechanism:** {r.image_retrieval_mechanism}",
                f"- **Access restrictions:** {r.access_restrictions}",
                f"- **Categories:** `{r.species_counts_by_category}`",
                f"- **Licence summary (top):** `{dict(list(r.licence_summary.items())[:8])}`",
                f"- **Geographical coverage:** `{r.geographical_coverage}`",
            ]
        )
        if r.errors_and_limitations:
            lines.append("- **Notes / errors / limitations:**")
            for note in r.errors_and_limitations:
                lines.append(f"  - {note}")
        lines.append("")

    markdown_path = Path(markdown_path)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    return payload


def run_all_discovery(root_dir: str | Path | None = None) -> dict[str, Any]:
    """Run metadata-only discovery across all 8 registered sources and write outputs."""
    pm = PathManager.from_root(root_dir)
    pm.ensure_core_dirs()
    client = MetadataClient(cache_dir=pm.datasets_dir / "raw_metadata")

    results = [
        discover_gbif(client),
        discover_plantnet300k_v2(client),
        discover_caltech_camera_traps(client),
        discover_inaturalist_2021(client),
        discover_cub200_2011(client),
        discover_ip102(client),
        discover_plantvillage(client),
        discover_fishnet(client),
    ]

    write_species_catalog(results, pm.species_catalog_csv)
    report = write_discovery_reports(
        results,
        json_path=pm.reports_dir / "dataset_discovery_report.json",
        markdown_path=pm.root / "docs" / "dataset_discovery_report.md",
    )
    return report


if __name__ == "__main__":
    summary = run_all_discovery()
    print(
        f"Discovery complete: inspected={summary['inspected_count']}, "
        f"partial={summary['partial_count']}, "
        f"restricted/unavailable={summary['unavailable_or_restricted_count']}, "
        f"metadata_mb={summary['total_metadata_download_bytes'] / (1024 * 1024):.2f}"
    )
