"""Registry of supported biodiversity datasets for HACKHERE.

All URLs, licensing summaries, and access constraints are based strictly on
verified official dataset documentation. No image URLs or per-image metadata
are fabricated here.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path


DATASET_SOURCES_CSV_HEADERS: list[str] = [
    "dataset_name",
    "kingdom_scope",
    "categories_supported",
    "homepage_url",
    "metadata_format",
    "download_mechanism",
    "licence_summary",
    "commercial_use_allowed",
    "access_restrictions",
    "approx_scale",
    "citation_notes",
    "metadata_only_supported",
]


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata specification for a supported external biodiversity dataset."""

    dataset_name: str
    kingdom_scope: str  # "animals", "plants", or "both"
    categories_supported: tuple[str, ...]
    homepage_url: str
    metadata_format: str
    download_mechanism: str
    licence_summary: str
    commercial_use_allowed: str  # "yes_with_attribution", "mixed_per_image", "no_non_commercial", "verify_source"
    access_restrictions: str
    approx_scale: str
    citation_notes: str
    metadata_only_supported: bool
    aliases: tuple[str, ...] = ()

    def to_csv_row(self) -> dict[str, str]:
        data = asdict(self)
        data["categories_supported"] = ";".join(self.categories_supported)
        data["metadata_only_supported"] = str(self.metadata_only_supported).lower()
        data.pop("aliases", None)
        return {k: str(data[k]) for k in DATASET_SOURCES_CSV_HEADERS}


_DATASET_SPECS: dict[str, DatasetSpec] = {
    "iNaturalist_2021": DatasetSpec(
        dataset_name="iNaturalist_2021",
        kingdom_scope="both",
        categories_supported=(
            "birds",
            "insects",
            "mammals",
            "aquatic",
            "reptiles",
            "amphibians",
            "other_animals",
            "trees",
            "flowers",
            "shrubs",
            "herbs",
            "ferns",
            "other_plants",
        ),
        homepage_url="https://github.com/visipedia/inat_comp/tree/master/2021",
        metadata_format="COCO-style JSON (train.json, val.json) with images, annotations, categories",
        download_mechanism=(
            "AWS S3 tarballs (train.json.tar.gz, val.json.tar.gz, image archives); "
            "granular raw licences available in s3://inaturalist-open-data (--no-sign-request)"
        ),
        licence_summary=(
            "Mixed per-image Creative Commons licences (CC0, CC-BY, CC-BY-NC, etc.) "
            "depending on individual observer settings; verify per-image licence."
        ),
        commercial_use_allowed="mixed_per_image",
        access_restrictions=(
            "Full image archives are very large (~2.7M train images; mini split ~500k). "
            "Inspect annotation JSONs before downloading; never fetch full archives automatically."
        ),
        approx_scale="10,000 species; ~2.7M train / 500k train-mini / 100k val images",
        citation_notes="Van Horn et al. / iNaturalist 2021 FGVC8 Competition (visipedia/inat_comp).",
        metadata_only_supported=True,
        aliases=("inaturalist", "inat2021", "inaturalist 2021", "inat_2021"),
    ),
    "IP102": DatasetSpec(
        dataset_name="IP102",
        kingdom_scope="animals",
        categories_supported=("insects",),
        homepage_url="https://github.com/xpwu95/IP102",
        metadata_format="Text split lists (train.txt, val.txt, test.txt) + classes.txt",
        download_mechanism="Manual download from author-linked archive hosts (GitHub README links)",
        licence_summary=(
            "Released for academic research; verify individual mirror terms and original "
            "image copyrights before redistribution or commercial use."
        ),
        commercial_use_allowed="verify_source",
        access_restrictions=(
            "Manual download required via external drives linked in repository; no official "
            "per-species direct image URL manifest."
        ),
        approx_scale="102 agricultural insect pest classes; ~75,000 images (long-tailed)",
        citation_notes="Wu et al., CVPR 2019 — IP102: A Large-Scale Benchmark Dataset for Insect Pest Recognition.",
        metadata_only_supported=True,
        aliases=("ip102",),
    ),
    "CUB_200_2011": DatasetSpec(
        dataset_name="CUB_200_2011",
        kingdom_scope="animals",
        categories_supported=("birds",),
        homepage_url="https://data.caltech.edu/records/65de6-vp158",
        metadata_format="Plain-text tables (images.txt, classes.txt, image_class_labels.txt, train_test_split.txt)",
        download_mechanism="Direct archive download (~1.1 GB tarball) from CaltechDATA",
        licence_summary=(
            "Caltech does not own image copyrights; restricted to non-commercial research "
            "and educational purposes only."
        ),
        commercial_use_allowed="no_non_commercial",
        access_restrictions=(
            "Non-commercial research/education only. Caltech notes overlap with ImageNet/Flickr, "
            "which can cause leakage with ImageNet-pretrained models."
        ),
        approx_scale="200 bird species; 11,788 images",
        citation_notes="Wah et al., 2011 — Caltech-UCSD Birds-200-2011.",
        metadata_only_supported=True,
        aliases=("cub", "cub-200-2011", "cub200", "cub_200"),
    ),
    "FishNet": DatasetSpec(
        dataset_name="FishNet",
        kingdom_scope="animals",
        categories_supported=("aquatic",),
        homepage_url="https://www.fishnet.ai/download",
        metadata_format="CSV/JSON annotations (taxonomy or detection bounding boxes)",
        download_mechanism="Direct download from FishNet portal / associated repository",
        licence_summary=(
            "CC BY-SA 4.0 (attribution and share-alike required). Note: verify whether you are "
            "using FishNet ICCV 2023 aquatic species taxonomy or Fishnet.AI fisheries imagery."
        ),
        commercial_use_allowed="yes_with_attribution",
        access_restrictions=(
            "Share-alike (CC BY-SA 4.0) applies to redistributed derivative datasets. "
            "Always confirm dataset variant (species recognition vs fisheries monitoring)."
        ),
        approx_scale="ICCV 2023 variant: ~94,532 images / 17,357 aquatic species",
        citation_notes="Verify exact FishNet variant citation (fishnet.ai / ICCV 2023 FishNet paper).",
        metadata_only_supported=True,
        aliases=("fishnet", "fish_net"),
    ),
    "Caltech_Camera_Traps": DatasetSpec(
        dataset_name="Caltech_Camera_Traps",
        kingdom_scope="animals",
        categories_supported=("mammals", "birds", "reptiles", "other_animals"),
        homepage_url="https://lila.science/datasets/caltech-camera-traps",
        metadata_format="LILA COCO-style JSON with location, seq_id, date_captured, rights_holder",
        download_mechanism="Open cloud buckets via LILA BC (AWS, GCP, Azure) after reading JSON metadata",
        licence_summary="Community Data License Agreement (CDLA) – Permissive, Version 1.0.",
        commercial_use_allowed="yes_with_attribution",
        access_restrictions=(
            "Large motion-triggered sequence dataset; MUST group splits by location/camera "
            "and seq_id to prevent severe data leakage. Many frames are empty or nocturnal."
        ),
        approx_scale="Hundreds of thousands of camera-trap frames across multiple locations",
        citation_notes="Beery et al., ECCV 2018 — Recognition in Terra Incognita (LILA BC).",
        metadata_only_supported=True,
        aliases=("caltech camera traps", "cct", "caltech_camera_traps"),
    ),
    "PlantNet_300K_v2": DatasetSpec(
        dataset_name="PlantNet_300K_v2",
        kingdom_scope="plants",
        categories_supported=("trees", "flowers", "shrubs", "herbs", "ferns", "other_plants"),
        homepage_url="https://zenodo.org/records/10419064",
        metadata_format="CSV tables (plantnet300K_metadata.csv and species_metadata.csv)",
        download_mechanism="Zenodo archive download (DOI: 10.5281/zenodo.10419064)",
        licence_summary=(
            "Per-image Creative Commons licences recorded in plantnet300K_metadata.csv "
            "(cc-by-sa, cc-by-nc, cc-by-nc-sa)."
        ),
        commercial_use_allowed="mixed_per_image",
        access_restrictions=(
            "Mixed per-image licences (must respect non-commercial tags and author attribution). "
            "Group images by PN_observation_id when splitting."
        ),
        approx_scale="1,000 plant species; ~306,087 images (pre-split train/val/test)",
        citation_notes="Garcin et al. / Pl@ntNet-300K v2 (Zenodo record 10419064).",
        metadata_only_supported=True,
        aliases=("plantnet", "pl@ntnet-300k", "pl@ntnet-300k v2", "plantnet300k", "plantnet_300k"),
    ),
    "PlantVillage": DatasetSpec(
        dataset_name="PlantVillage",
        kingdom_scope="plants",
        categories_supported=("herbs", "shrubs", "trees", "other_plants"),
        homepage_url="https://github.com/spMohanty/PlantVillage-Dataset",
        metadata_format="Directory hierarchy (Species___Condition folders) or metadata CSV",
        download_mechanism="Git repository / Hugging Face / Mendeley Data mirrors",
        licence_summary="Typically CC0 (Public Domain) or CC BY-SA depending on distribution mirror; verify mirror.",
        commercial_use_allowed="verify_source",
        access_restrictions=(
            "Lab-captured single-leaf images; strong domain gap vs wild field photos. "
            "Folder names include disease labels — do not silently discard or confuse disease vs species."
        ),
        approx_scale="~54,000 leaf images across 38 crop-disease classes",
        citation_notes="Hughes & Salathé (2015) / Mohanty et al. (2016).",
        metadata_only_supported=True,
        aliases=("plantvillage", "plant_village"),
    ),
    "GBIF": DatasetSpec(
        dataset_name="GBIF",
        kingdom_scope="both",
        categories_supported=(
            "birds",
            "insects",
            "mammals",
            "aquatic",
            "reptiles",
            "amphibians",
            "other_animals",
            "trees",
            "flowers",
            "shrubs",
            "herbs",
            "ferns",
            "other_plants",
        ),
        homepage_url="https://www.gbif.org/",
        metadata_format="Darwin Core Archive (occurrence.txt, multimedia.txt) or Occurrence API JSON",
        download_mechanism=(
            "Metadata/occurrence query via GBIF Occurrence API or DWCA export; media files "
            "are hosted externally by original publishers (URLs only)."
        ),
        licence_summary=(
            "Standardized CC0, CC BY, or CC BY-NC licences per dataset/record. "
            "Download DOIs must be cited under the GBIF Data User Agreement."
        ),
        commercial_use_allowed="mixed_per_image",
        access_restrictions=(
            "GBIF does not host image binaries; external publisher URLs may experience link rot "
            "or rate limits. Filter out CC BY-NC for commercial usage."
        ),
        approx_scale="Global biodiversity aggregator (billions of occurrence records; media varies by taxon)",
        citation_notes="Cite the GBIF-minted download DOI and individual publisher attributions.",
        metadata_only_supported=True,
        aliases=("gbif",),
    ),
}


class DatasetRegistry:
    """Lookup, registration, and export interface for supported biodiversity datasets."""

    def __init__(self, extra_specs: list[DatasetSpec] | None = None) -> None:
        self._specs: dict[str, DatasetSpec] = dict(_DATASET_SPECS)
        self._alias_index: dict[str, str] = {}
        self._rebuild_aliases()
        if extra_specs:
            for spec in extra_specs:
                self.register(spec)

    def _rebuild_aliases(self) -> None:
        self._alias_index.clear()
        for canonical_name, spec in self._specs.items():
            self._alias_index[canonical_name.lower()] = canonical_name
            for alias in spec.aliases:
                self._alias_index[alias.lower()] = canonical_name

    def register(self, spec: DatasetSpec) -> None:
        """Register a new dataset specification (allows extending without editing core code)."""
        self._specs[spec.dataset_name] = spec
        self._rebuild_aliases()

    def resolve_name(self, name: str) -> str:
        """Resolve a dataset name or alias to its canonical registry name."""
        key = (name or "").strip().lower()
        if key not in self._alias_index:
            raise KeyError(
                f"Unknown dataset {name!r}. Supported datasets: {self.list_names()}"
            )
        return self._alias_index[key]

    def get(self, name: str) -> DatasetSpec:
        """Return the :class:`DatasetSpec` for ``name`` (alias-insensitive)."""
        return self._specs[self.resolve_name(name)]

    def list_names(self) -> list[str]:
        """Return sorted canonical dataset names."""
        return sorted(self._specs.keys())

    def list_specs(self, kingdom: str | None = None) -> list[DatasetSpec]:
        """Return registered datasets, optionally filtered by kingdom (``animals``/``plants``)."""
        specs = [self._specs[k] for k in self.list_names()]
        if kingdom is None:
            return specs
        k = kingdom.strip().lower()
        if k in {"animal", "animals"}:
            k = "animals"
        elif k in {"plant", "plants"}:
            k = "plants"
        return [s for s in specs if s.kingdom_scope in {k, "both"}]

    def export_csv(self, output_path: Path) -> Path:
        """Write all registered dataset sources to ``dataset_sources.csv``."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=DATASET_SOURCES_CSV_HEADERS)
            writer.writeheader()
            for spec in self.list_specs():
                writer.writerow(spec.to_csv_row())
        return output_path
