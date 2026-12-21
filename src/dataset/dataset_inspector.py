"""Dataset metadata inspection and per-source metadata adapters.

Strictly inspects metadata BEFORE downloading any images.
Never fabricates image URLs, licences, or observations.
"""

from __future__ import annotations

import csv
import json
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

from src.dataset.dataset_registry import DatasetRegistry
from src.dataset.taxonomy_mapper import (
    infer_animal_category_from_class,
    infer_plant_category_from_hint,
    normalize_category,
    normalize_kingdom,
    validate_taxonomy,
)
from src.utils.logging_config import get_logger

logger = get_logger("dataset.inspector")


@dataclass(frozen=True)
class MetadataRecord:
    """Normalized metadata record produced by any dataset adapter."""

    dataset_source: str
    original_image_id: str
    kingdom: str
    biological_category: str
    scientific_name: str
    common_name: str
    source_url_or_path: str
    licence: str = "unknown"
    attribution: str = ""
    width: int | None = None
    height: int | None = None
    latitude: float | None = None
    longitude: float | None = None
    location_id: str = ""
    observation_date: str = ""
    collection_or_recording_id: str = ""
    original_observation_id: str = ""
    raw_label: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InspectionReport:
    """Summary produced by inspecting a dataset's metadata before any download."""

    dataset_name: str
    metadata_path: str
    total_records: int
    valid_taxonomy_records: int
    invalid_or_unidentified_records: int
    missing_source_locator_records: int
    species_counts: dict[str, int]
    species_common_names: dict[str, str]
    species_categories: dict[str, str]
    licence_counts: dict[str, int]
    kingdom_counts: dict[str, int]
    category_counts: dict[str, int]
    records_with_coordinates: int
    records_with_group_id: int
    invalid_reasons: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _safe_int(value: Any) -> int | None:
    if value in (None, "", "None", "null"):
        return None
    try:
        return int(float(str(value).strip()))
    except (ValueError, TypeError):
        return None


def _safe_float(value: Any) -> float | None:
    if value in (None, "", "None", "null"):
        return None
    try:
        return float(str(value).strip())
    except (ValueError, TypeError):
        return None


def _clean_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


class BaseDatasetAdapter(ABC):
    """Abstract adapter interface for parsing metadata from a biodiversity dataset."""

    dataset_name: str = ""

    @abstractmethod
    def iter_records(
        self,
        metadata_path: Path,
        default_kingdom: str | None = None,
        default_category: str | None = None,
    ) -> Iterator[MetadataRecord]:
        """Yield normalized :class:`MetadataRecord` items without downloading media."""


class INaturalist2021Adapter(BaseDatasetAdapter):
    """Adapter for iNaturalist 2021 COCO-style JSON metadata (`train.json` / `val.json`)."""

    dataset_name = "iNaturalist_2021"

    def iter_records(
        self,
        metadata_path: Path,
        default_kingdom: str | None = None,
        default_category: str | None = None,
    ) -> Iterator[MetadataRecord]:
        with metadata_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)

        categories = {c["id"]: c for c in data.get("categories", [])}
        licenses = {
            str(lic.get("id")): _clean_str(lic.get("url") or lic.get("name"))
            for lic in data.get("licenses", [])
            if isinstance(lic, dict)
        }
        annotations_by_image: dict[Any, dict[str, Any]] = {}
        for ann in data.get("annotations", []):
            annotations_by_image[ann.get("image_id")] = ann

        for img in data.get("images", []):
            img_id = img.get("id")
            ann = annotations_by_image.get(img_id, {})
            cat = categories.get(ann.get("category_id"), {})

            raw_kingdom = _clean_str(cat.get("kingdom")) or (default_kingdom or "")
            raw_class = _clean_str(cat.get("class"))
            raw_super = _clean_str(cat.get("supercategory"))

            try:
                norm_kingdom = normalize_kingdom(raw_kingdom)
            except ValueError:
                norm_kingdom = "animals" if raw_class.lower() in {"aves", "insecta", "mammalia", "reptilia", "amphibia"} else (default_kingdom or "")

            if default_category and norm_kingdom:
                try:
                    norm_cat = normalize_category(norm_kingdom, default_category)
                except ValueError:
                    norm_cat = default_category
            elif norm_kingdom == "animals":
                norm_cat = infer_animal_category_from_class(raw_class or raw_super)
            elif norm_kingdom == "plants":
                norm_cat = infer_plant_category_from_hint(raw_super or raw_class)
            else:
                norm_cat = ""

            scientific = _clean_str(cat.get("name"))
            common = _clean_str(cat.get("common_name"))
            source_locator = _clean_str(img.get("url") or img.get("file_name"))
            raw_lic = _clean_str(img.get("license"))
            licence = licenses.get(raw_lic, raw_lic) or "verify_inat_source"

            yield MetadataRecord(
                dataset_source=self.dataset_name,
                original_image_id=_clean_str(img_id),
                kingdom=norm_kingdom,
                biological_category=norm_cat,
                scientific_name=scientific,
                common_name=common,
                source_url_or_path=source_locator,
                licence=licence,
                attribution=_clean_str(img.get("rights_holder") or img.get("attribution")),
                width=_safe_int(img.get("width")),
                height=_safe_int(img.get("height")),
                latitude=_safe_float(img.get("latitude")),
                longitude=_safe_float(img.get("longitude")),
                location_id=_clean_str(img.get("location")),
                observation_date=_clean_str(img.get("date")),
                collection_or_recording_id=_clean_str(img.get("observation_id")),
                original_observation_id=_clean_str(img.get("observation_id")),
                raw_label=scientific,
            )


class PlantNet300Kv2Adapter(BaseDatasetAdapter):
    """Adapter for Pl@ntNet-300K v2 CSV metadata files.

    Expects ``metadata_path`` to be a directory containing
    ``plantnet300K_metadata.csv`` and ``species_metadata.csv``, or directly the
    path to ``plantnet300K_metadata.csv`` (with ``species_metadata.csv`` alongside).
    """

    dataset_name = "PlantNet_300K_v2"

    def iter_records(
        self,
        metadata_path: Path,
        default_kingdom: str | None = None,
        default_category: str | None = None,
    ) -> Iterator[MetadataRecord]:
        if metadata_path.is_dir():
            meta_csv = metadata_path / "plantnet300K_metadata.csv"
            species_csv = metadata_path / "species_metadata.csv"
            base_dir = metadata_path
        else:
            meta_csv = metadata_path
            species_csv = metadata_path.parent / "species_metadata.csv"
            base_dir = metadata_path.parent

        if not meta_csv.exists():
            raise FileNotFoundError(f"Pl@ntNet metadata CSV not found: {meta_csv}")

        species_lookup: dict[str, dict[str, str]] = {}
        if species_csv.exists():
            with species_csv.open("r", encoding="utf-8", newline="") as sfh:
                for row in csv.DictReader(sfh):
                    sid = _clean_str(row.get("species_id"))
                    species_lookup[sid] = {k: _clean_str(v) for k, v in row.items()}

        category = normalize_category("plants", default_category or "other_plants")

        with meta_csv.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                sid = _clean_str(row.get("species_id"))
                sp = species_lookup.get(sid, {})
                scientific = sp.get("species") or sp.get("full_species") or _clean_str(row.get("species"))
                split_name = _clean_str(row.get("split"))
                pn_hash = _clean_str(row.get("PN_hash") or row.get("image_id"))
                rel_guess = (
                    str((base_dir / "images" / split_name / sid.zfill(4) / f"{pn_hash}.jpg"))
                    if (split_name and sid.isdigit() and pn_hash)
                    else _clean_str(row.get("image_path") or row.get("url"))
                )
                obs_id = _clean_str(row.get("PN_observation_id"))
                organ = _clean_str(row.get("organ"))

                yield MetadataRecord(
                    dataset_source=self.dataset_name,
                    original_image_id=pn_hash or obs_id,
                    kingdom="plants",
                    biological_category=category,
                    scientific_name=scientific,
                    common_name=sp.get("common_name", ""),
                    source_url_or_path=rel_guess,
                    licence=_clean_str(row.get("license")) or "verify_plantnet_licence",
                    attribution=_clean_str(row.get("author")),
                    collection_or_recording_id=obs_id,
                    original_observation_id=obs_id,
                    raw_label=sp.get("full_species") or scientific,
                    notes=f"organ={organ};split={split_name}" if (organ or split_name) else "",
                )


class CUB200Adapter(BaseDatasetAdapter):
    """Adapter for CUB-200-2011 plain-text metadata directory."""

    dataset_name = "CUB_200_2011"

    def iter_records(
        self,
        metadata_path: Path,
        default_kingdom: str | None = None,
        default_category: str | None = None,
    ) -> Iterator[MetadataRecord]:
        base = metadata_path if metadata_path.is_dir() else metadata_path.parent
        images_txt = base / "images.txt"
        classes_txt = base / "classes.txt"
        labels_txt = base / "image_class_labels.txt"

        for required in (images_txt, classes_txt, labels_txt):
            if not required.exists():
                raise FileNotFoundError(f"CUB-200-2011 metadata file missing: {required}")

        classes: dict[str, str] = {}
        with classes_txt.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.strip().split(None, 1)
                if len(parts) == 2:
                    classes[parts[0]] = parts[1]

        img_labels: dict[str, str] = {}
        with labels_txt.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.strip().split()
                if len(parts) == 2:
                    img_labels[parts[0]] = parts[1]

        with images_txt.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.strip().split(None, 1)
                if len(parts) != 2:
                    continue
                img_id, rel_path = parts
                class_id = img_labels.get(img_id, "")
                raw_cls = classes.get(class_id, "")
                # Typical format: "001.Black_footed_Albatross"
                common_name = raw_cls.split(".", 1)[-1].replace("_", " ").strip()

                yield MetadataRecord(
                    dataset_source=self.dataset_name,
                    original_image_id=img_id,
                    kingdom="animals",
                    biological_category="birds",
                    # CUB-200-2011 ships common names only; do NOT fabricate scientific names.
                    scientific_name="",
                    common_name=common_name,
                    source_url_or_path=str(base / "images" / rel_path),
                    licence="non_commercial_research_education_only",
                    attribution="Caltech-UCSD Birds-200-2011 (Wah et al., 2011)",
                    raw_label=raw_cls,
                    notes=(
                        "scientific_name_mapping_required: CUB-200-2011 metadata uses common names; "
                        "supply an audited taxonomy mapping table before ingesting."
                    ),
                )


class CaltechCameraTrapsAdapter(BaseDatasetAdapter):
    """Adapter for LILA BC Caltech Camera Traps COCO-style JSON metadata."""

    dataset_name = "Caltech_Camera_Traps"

    def iter_records(
        self,
        metadata_path: Path,
        default_kingdom: str | None = None,
        default_category: str | None = None,
    ) -> Iterator[MetadataRecord]:
        with metadata_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)

        categories = {c["id"]: c for c in data.get("categories", [])}
        annotations_by_image: dict[Any, dict[str, Any]] = {}
        for ann in data.get("annotations", []):
            annotations_by_image[ann.get("image_id")] = ann

        for img in data.get("images", []):
            img_id = img.get("id")
            ann = annotations_by_image.get(img_id, {})
            cat = categories.get(ann.get("category_id"), {})
            raw_name = _clean_str(cat.get("name"))
            scientific = _clean_str(cat.get("scientific_name"))
            norm_cat = normalize_category("animals", default_category or "mammals")
            loc_id = _clean_str(img.get("location"))
            seq_id = _clean_str(img.get("seq_id"))
            group_id = f"loc:{loc_id}|seq:{seq_id}" if (loc_id or seq_id) else ""

            yield MetadataRecord(
                dataset_source=self.dataset_name,
                original_image_id=_clean_str(img_id),
                kingdom="animals",
                biological_category=norm_cat,
                scientific_name=scientific,
                common_name=raw_name,
                source_url_or_path=_clean_str(img.get("url") or img.get("file_name")),
                licence="CDLA-Permissive-1.0",
                attribution=_clean_str(img.get("rights_holder") or "Caltech Camera Traps / LILA BC"),
                width=_safe_int(img.get("width")),
                height=_safe_int(img.get("height")),
                location_id=loc_id,
                observation_date=_clean_str(img.get("date_captured")),
                collection_or_recording_id=group_id,
                original_observation_id=seq_id,
                raw_label=raw_name,
                notes="group_by_location_and_seq_id_mandatory" if group_id else "",
            )


class IP102Adapter(BaseDatasetAdapter):
    """Adapter for IP102 metadata CSV or classes.txt + split list files."""

    dataset_name = "IP102"

    def iter_records(
        self,
        metadata_path: Path,
        default_kingdom: str | None = None,
        default_category: str | None = None,
    ) -> Iterator[MetadataRecord]:
        if metadata_path.is_file() and metadata_path.suffix.lower() == ".csv":
            yield from GenericCSVAdapter(dataset_name=self.dataset_name).iter_records(
                metadata_path, default_kingdom="animals", default_category="insects"
            )
            return

        base = metadata_path if metadata_path.is_dir() else metadata_path.parent
        classes_txt = base / "classes.txt"
        classes: dict[str, str] = {}
        if classes_txt.exists():
            with classes_txt.open("r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.strip().split(None, 1)
                    if len(parts) == 2:
                        classes[parts[0]] = parts[1]

        for split_file in ("train.txt", "val.txt", "test.txt"):
            sf = base / split_file
            if not sf.exists():
                continue
            with sf.open("r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.strip().split()
                    if len(parts) < 2:
                        continue
                    rel_path, label_id = parts[0], parts[1]
                    raw_cls = classes.get(label_id, label_id)
                    yield MetadataRecord(
                        dataset_source=self.dataset_name,
                        original_image_id=Path(rel_path).stem,
                        kingdom="animals",
                        biological_category="insects",
                        scientific_name="",
                        common_name=raw_cls,
                        source_url_or_path=str(base / rel_path),
                        licence="verify_ip102_source_terms",
                        attribution="IP102 (Wu et al., CVPR 2019)",
                        raw_label=raw_cls,
                        notes=f"split={split_file};scientific_name_mapping_required",
                    )


class FishNetAdapter(BaseDatasetAdapter):
    """Adapter for FishNet CSV metadata (aquatic species taxonomy variant)."""

    dataset_name = "FishNet"

    def iter_records(
        self,
        metadata_path: Path,
        default_kingdom: str | None = None,
        default_category: str | None = None,
    ) -> Iterator[MetadataRecord]:
        with metadata_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                sci = _clean_str(
                    row.get("scientific_name") or row.get("Species") or row.get("species")
                )
                common = _clean_str(row.get("common_name") or row.get("CommonName"))
                img_id = _clean_str(row.get("image_id") or row.get("image") or row.get("id"))
                locator = _clean_str(
                    row.get("url") or row.get("image_url") or row.get("image_path") or row.get("image")
                )
                yield MetadataRecord(
                    dataset_source=self.dataset_name,
                    original_image_id=img_id,
                    kingdom="animals",
                    biological_category="aquatic",
                    scientific_name=sci,
                    common_name=common,
                    source_url_or_path=locator,
                    licence=_clean_str(row.get("licence") or row.get("license")) or "CC-BY-SA-4.0",
                    attribution=_clean_str(row.get("attribution")) or "FishNet",
                    width=_safe_int(row.get("width")),
                    height=_safe_int(row.get("height")),
                    raw_label=sci or common,
                )


class PlantVillageAdapter(BaseDatasetAdapter):
    """Adapter for PlantVillage metadata CSV or local folder structure."""

    dataset_name = "PlantVillage"

    def iter_records(
        self,
        metadata_path: Path,
        default_kingdom: str | None = None,
        default_category: str | None = None,
    ) -> Iterator[MetadataRecord]:
        if metadata_path.is_file() and metadata_path.suffix.lower() == ".csv":
            yield from GenericCSVAdapter(dataset_name=self.dataset_name).iter_records(
                metadata_path,
                default_kingdom="plants",
                default_category=default_category or "other_plants",
            )
            return

        if not metadata_path.is_dir():
            raise FileNotFoundError(f"PlantVillage directory not found: {metadata_path}")

        category = normalize_category("plants", default_category or "other_plants")
        for class_dir in sorted(p for p in metadata_path.iterdir() if p.is_dir()):
            raw_cls = class_dir.name
            plant_part = raw_cls.split("___", 1)[0].replace("_", " ").strip()
            for img_path in sorted(p for p in class_dir.iterdir() if p.is_file()):
                yield MetadataRecord(
                    dataset_source=self.dataset_name,
                    original_image_id=img_path.stem,
                    kingdom="plants",
                    biological_category=category,
                    # PlantVillage folders use common crop + disease names, not binomials.
                    scientific_name="",
                    common_name=plant_part,
                    source_url_or_path=str(img_path),
                    licence="verify_plantvillage_mirror_licence",
                    attribution="PlantVillage Dataset",
                    raw_label=raw_cls,
                    notes="disease_label_preserved;scientific_name_mapping_required",
                )


class GBIFAdapter(BaseDatasetAdapter):
    """Adapter for GBIF occurrence/multimedia exports (CSV/TSV or API JSON)."""

    dataset_name = "GBIF"

    def iter_records(
        self,
        metadata_path: Path,
        default_kingdom: str | None = None,
        default_category: str | None = None,
    ) -> Iterator[MetadataRecord]:
        suffix = metadata_path.suffix.lower()
        if suffix == ".json":
            with metadata_path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
            items = payload.get("results", payload if isinstance(payload, list) else [])
            for occ in items:
                occ_id = _clean_str(occ.get("key") or occ.get("gbifID"))
                raw_kingdom = _clean_str(occ.get("kingdom")) or (default_kingdom or "")
                try:
                    norm_kingdom = normalize_kingdom(raw_kingdom)
                except ValueError:
                    norm_kingdom = raw_kingdom
                if default_category and norm_kingdom in {"animals", "plants"}:
                    norm_cat = normalize_category(norm_kingdom, default_category)
                elif norm_kingdom == "animals":
                    norm_cat = infer_animal_category_from_class(_clean_str(occ.get("class")))
                elif norm_kingdom == "plants":
                    norm_cat = infer_plant_category_from_hint(_clean_str(occ.get("class")))
                else:
                    norm_cat = ""

                sci = _clean_str(occ.get("species") or occ.get("scientificName"))
                common = _clean_str(occ.get("vernacularName"))
                media_list = occ.get("media") or []
                if not media_list:
                    yield MetadataRecord(
                        dataset_source=self.dataset_name,
                        original_image_id=occ_id,
                        kingdom=norm_kingdom,
                        biological_category=norm_cat,
                        scientific_name=sci,
                        common_name=common,
                        source_url_or_path="",
                        licence=_clean_str(occ.get("license")) or "verify_gbif_licence",
                        attribution=_clean_str(occ.get("rightsHolder") or occ.get("publisher")),
                        latitude=_safe_float(occ.get("decimalLatitude")),
                        longitude=_safe_float(occ.get("decimalLongitude")),
                        observation_date=_clean_str(occ.get("eventDate")),
                        collection_or_recording_id=occ_id,
                        original_observation_id=occ_id,
                        raw_label=_clean_str(occ.get("scientificName")),
                    )
                    continue

                for idx, media in enumerate(media_list):
                    if _clean_str(media.get("type")).lower() not in {"stillimage", "image", ""}:
                        continue
                    yield MetadataRecord(
                        dataset_source=self.dataset_name,
                        original_image_id=f"{occ_id}_{idx}",
                        kingdom=norm_kingdom,
                        biological_category=norm_cat,
                        scientific_name=sci,
                        common_name=common,
                        source_url_or_path=_clean_str(media.get("identifier")),
                        licence=_clean_str(media.get("license") or occ.get("license")) or "verify_gbif_licence",
                        attribution=_clean_str(media.get("rightsHolder") or media.get("creator") or occ.get("publisher")),
                        latitude=_safe_float(occ.get("decimalLatitude")),
                        longitude=_safe_float(occ.get("decimalLongitude")),
                        observation_date=_clean_str(occ.get("eventDate")),
                        collection_or_recording_id=occ_id,
                        original_observation_id=occ_id,
                        raw_label=_clean_str(occ.get("scientificName")),
                    )
            return

        delimiter = "\t" if suffix == ".tsv" else ","
        with metadata_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh, delimiter=delimiter):
                occ_id = _clean_str(row.get("gbifID") or row.get("occurrenceID") or row.get("original_image_id"))
                raw_kingdom = _clean_str(row.get("kingdom")) or (default_kingdom or "")
                try:
                    norm_kingdom = normalize_kingdom(raw_kingdom)
                except ValueError:
                    norm_kingdom = raw_kingdom
                if default_category and norm_kingdom in {"animals", "plants"}:
                    norm_cat = normalize_category(norm_kingdom, default_category)
                elif norm_kingdom == "animals":
                    norm_cat = infer_animal_category_from_class(_clean_str(row.get("class")))
                elif norm_kingdom == "plants":
                    norm_cat = infer_plant_category_from_hint(_clean_str(row.get("class")))
                else:
                    norm_cat = ""

                sci = _clean_str(row.get("species") or row.get("scientificName") or row.get("scientific_name"))
                yield MetadataRecord(
                    dataset_source=self.dataset_name,
                    original_image_id=occ_id,
                    kingdom=norm_kingdom,
                    biological_category=norm_cat,
                    scientific_name=sci,
                    common_name=_clean_str(row.get("vernacularName") or row.get("common_name")),
                    source_url_or_path=_clean_str(row.get("identifier") or row.get("associatedMedia") or row.get("url")),
                    licence=_clean_str(row.get("license") or row.get("licence")) or "verify_gbif_licence",
                    attribution=_clean_str(row.get("rightsHolder") or row.get("creator") or row.get("publisher")),
                    latitude=_safe_float(row.get("decimalLatitude") or row.get("latitude")),
                    longitude=_safe_float(row.get("decimalLongitude") or row.get("longitude")),
                    observation_date=_clean_str(row.get("eventDate") or row.get("observation_date")),
                    collection_or_recording_id=_clean_str(row.get("collection_or_recording_id") or occ_id),
                    original_observation_id=occ_id,
                    raw_label=_clean_str(row.get("scientificName") or sci),
                )


class GenericCSVAdapter(BaseDatasetAdapter):
    """Flexible adapter for normalized local metadata CSVs."""

    def __init__(self, dataset_name: str = "custom_csv") -> None:
        self.dataset_name = dataset_name

    def iter_records(
        self,
        metadata_path: Path,
        default_kingdom: str | None = None,
        default_category: str | None = None,
    ) -> Iterator[MetadataRecord]:
        with metadata_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                kingdom = _clean_str(row.get("kingdom")) or (default_kingdom or "")
                category = _clean_str(row.get("biological_category") or row.get("category")) or (default_category or "")
                yield MetadataRecord(
                    dataset_source=_clean_str(row.get("dataset_source")) or self.dataset_name,
                    original_image_id=_clean_str(row.get("original_image_id") or row.get("image_id")),
                    kingdom=kingdom,
                    biological_category=category,
                    scientific_name=_clean_str(row.get("scientific_name")),
                    common_name=_clean_str(row.get("common_name")),
                    source_url_or_path=_clean_str(row.get("source_url_or_path") or row.get("url") or row.get("image_path")),
                    licence=_clean_str(row.get("licence") or row.get("license")) or "unknown",
                    attribution=_clean_str(row.get("attribution")),
                    width=_safe_int(row.get("width")),
                    height=_safe_int(row.get("height")),
                    latitude=_safe_float(row.get("latitude")),
                    longitude=_safe_float(row.get("longitude")),
                    location_id=_clean_str(row.get("location_id")),
                    observation_date=_clean_str(row.get("observation_date")),
                    collection_or_recording_id=_clean_str(row.get("collection_or_recording_id")),
                    original_observation_id=_clean_str(row.get("original_observation_id")),
                    raw_label=_clean_str(row.get("raw_label") or row.get("scientific_name")),
                    notes=_clean_str(row.get("notes")),
                )


class DatasetInspector:
    """Dispatches metadata inspection to the right dataset adapter."""

    def __init__(self, registry: DatasetRegistry | None = None) -> None:
        self.registry = registry or DatasetRegistry()
        self._adapters: dict[str, BaseDatasetAdapter] = {
            "iNaturalist_2021": INaturalist2021Adapter(),
            "PlantNet_300K_v2": PlantNet300Kv2Adapter(),
            "CUB_200_2011": CUB200Adapter(),
            "Caltech_Camera_Traps": CaltechCameraTrapsAdapter(),
            "IP102": IP102Adapter(),
            "FishNet": FishNetAdapter(),
            "PlantVillage": PlantVillageAdapter(),
            "GBIF": GBIFAdapter(),
        }

    def register_adapter(self, dataset_name: str, adapter: BaseDatasetAdapter) -> None:
        self._adapters[dataset_name] = adapter

    def get_adapter(self, dataset_name: str) -> BaseDatasetAdapter:
        canonical = self.registry.resolve_name(dataset_name)
        return self._adapters[canonical]

    def load_records(
        self,
        dataset_name: str,
        metadata_path: str | Path,
        default_kingdom: str | None = None,
        default_category: str | None = None,
    ) -> list[MetadataRecord]:
        """Parse metadata records from disk without downloading images."""
        path = Path(metadata_path)
        if not path.exists():
            raise FileNotFoundError(f"Metadata path does not exist: {path}")
        adapter = self.get_adapter(dataset_name)
        return list(
            adapter.iter_records(
                path,
                default_kingdom=default_kingdom,
                default_category=default_category,
            )
        )

    def inspect_metadata(
        self,
        dataset_name: str,
        metadata_path: str | Path,
        default_kingdom: str | None = None,
        default_category: str | None = None,
    ) -> InspectionReport:
        """Inspect metadata and summarize species counts, licences, and data quality."""
        canonical = self.registry.resolve_name(dataset_name)
        path = Path(metadata_path)
        if not path.exists():
            raise FileNotFoundError(f"Metadata path does not exist: {path}")

        adapter = self.get_adapter(canonical)

        total = 0
        valid_tax = 0
        invalid_tax = 0
        missing_locator = 0
        with_coords = 0
        with_group = 0

        species_counts: Counter[str] = Counter()
        species_common: dict[str, str] = {}
        species_cat: dict[str, str] = {}
        licence_counts: Counter[str] = Counter()
        kingdom_counts: Counter[str] = Counter()
        category_counts: Counter[str] = Counter()
        invalid_reasons: Counter[str] = Counter()

        for rec in adapter.iter_records(
            path,
            default_kingdom=default_kingdom,
            default_category=default_category,
        ):
            total += 1
            licence_counts[rec.licence or "unknown"] += 1
            if not rec.source_url_or_path:
                missing_locator += 1
            if rec.latitude is not None and rec.longitude is not None:
                with_coords += 1
            if rec.collection_or_recording_id or rec.location_id or rec.original_observation_id:
                with_group += 1

            tax = validate_taxonomy(rec.scientific_name, rec.kingdom, rec.biological_category)
            if not tax.is_valid:
                invalid_tax += 1
                invalid_reasons[f"{tax.status}:{tax.reason}"] += 1
                continue

            valid_tax += 1
            species_counts[tax.scientific_name] += 1
            kingdom_counts[tax.kingdom] += 1
            category_counts[tax.category] += 1
            species_cat[tax.scientific_name] = tax.category
            if rec.common_name and tax.scientific_name not in species_common:
                species_common[tax.scientific_name] = rec.common_name

        logger.info(
            "Inspected %s (%s): total=%d, valid_taxonomy=%d, invalid=%d, unique_species=%d",
            canonical,
            path.name,
            total,
            valid_tax,
            invalid_tax,
            len(species_counts),
        )

        return InspectionReport(
            dataset_name=canonical,
            metadata_path=str(path),
            total_records=total,
            valid_taxonomy_records=valid_tax,
            invalid_or_unidentified_records=invalid_tax,
            missing_source_locator_records=missing_locator,
            species_counts=dict(species_counts.most_common()),
            species_common_names=species_common,
            species_categories=species_cat,
            licence_counts=dict(licence_counts.most_common()),
            kingdom_counts=dict(kingdom_counts.most_common()),
            category_counts=dict(category_counts.most_common()),
            records_with_coordinates=with_coords,
            records_with_group_id=with_group,
            invalid_reasons=dict(invalid_reasons.most_common()),
        )
