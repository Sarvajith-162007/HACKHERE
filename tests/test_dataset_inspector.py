"""Unit tests for DatasetRegistry, TaxonomyMapper, and DatasetInspector adapters.

All fixtures below are minimal synthetic test records created inside tmp_path.
They do not represent real dataset records or real image URLs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.dataset.dataset_inspector import DatasetInspector
from src.dataset.dataset_registry import DatasetRegistry
from src.dataset.taxonomy_mapper import (
    make_species_id,
    strip_author_citation,
    validate_taxonomy,
)


def test_registry_contains_all_required_datasets() -> None:
    registry = DatasetRegistry()
    names = set(registry.list_names())
    expected = {
        "iNaturalist_2021",
        "IP102",
        "CUB_200_2011",
        "FishNet",
        "Caltech_Camera_Traps",
        "PlantNet_300K_v2",
        "PlantVillage",
        "GBIF",
    }
    assert expected.issubset(names)
    assert registry.resolve_name("inaturalist") == "iNaturalist_2021"
    assert registry.resolve_name("pl@ntnet-300k v2") == "PlantNet_300K_v2"
    assert registry.resolve_name("cub-200-2011") == "CUB_200_2011"


def test_taxonomy_mapper_canonicalization_and_rejection() -> None:
    assert make_species_id("Pavo cristatus") == "pavo_cristatus"
    assert make_species_id("Hibiscus rosa-sinensis L.") == "hibiscus_rosa_sinensis"
    assert strip_author_citation("Ficus benghalensis L.") == "Ficus benghalensis"

    valid = validate_taxonomy("Pavo cristatus", "animal", "bird")
    assert valid.is_valid
    assert valid.kingdom == "animals"
    assert valid.category == "birds"
    assert valid.species_id == "pavo_cristatus"

    # Ambiguous / unidentified / genus-only names must be rejected.
    for bad in ("", "Unknown", "Pavo sp.", "Pavo", "Corvus cf. splendens"):
        res = validate_taxonomy(bad, "animals", "birds")
        assert not res.is_valid, f"Expected {bad!r} to be rejected"

    # Invalid category for kingdom must be rejected.
    mismatch = validate_taxonomy("Pavo cristatus", "plants", "birds")
    assert not mismatch.is_valid


def test_inspect_inaturalist_mock_json(tmp_path: Path) -> None:
    mock_json = tmp_path / "mock_inat.json"
    payload = {
        "categories": [
            {"id": 1, "name": "Pavo cristatus", "common_name": "Indian Peafowl", "kingdom": "Animalia", "class": "Aves"},
            {"id": 2, "name": "Corvus sp.", "common_name": "Unidentified Crow", "kingdom": "Animalia", "class": "Aves"},
            {"id": 3, "name": "Hibiscus rosa-sinensis", "common_name": "Chinese Hibiscus", "kingdom": "Plantae", "supercategory": "Flowers"},
        ],
        "images": [
            {"id": 101, "file_name": "mock/a.jpg", "width": 800, "height": 600, "license": "CC-BY", "latitude": 11.41, "longitude": 76.69, "observation_id": "obs_1"},
            {"id": 102, "file_name": "mock/b.jpg", "width": 640, "height": 480, "license": "CC0", "observation_id": "obs_2"},
            {"id": 103, "file_name": "mock/c.jpg", "width": 500, "height": 500, "license": "CC-BY-NC"},
            {"id": 104, "file_name": "", "width": 500, "height": 500, "license": "CC-BY"},
        ],
        "annotations": [
            {"image_id": 101, "category_id": 1},
            {"image_id": 102, "category_id": 1},
            {"image_id": 103, "category_id": 2},
            {"image_id": 104, "category_id": 3},
        ],
    }
    mock_json.write_text(json.dumps(payload), encoding="utf-8")

    inspector = DatasetInspector()
    report = inspector.inspect_metadata("iNaturalist_2021", mock_json)

    assert report.total_records == 4
    assert report.valid_taxonomy_records == 3
    assert report.invalid_or_unidentified_records == 1
    assert report.missing_source_locator_records == 1
    assert report.species_counts == {"Pavo cristatus": 2, "Hibiscus rosa-sinensis": 1}
    assert report.records_with_coordinates == 1
    assert report.records_with_group_id == 2
    assert report.licence_counts["CC-BY"] == 2


def test_inspect_plantnet_mock_csv(tmp_path: Path) -> None:
    (tmp_path / "species_metadata.csv").write_text(
        "species_id,species,full_species\n0,Hibiscus rosa-sinensis,Hibiscus rosa-sinensis L.\n",
        encoding="utf-8",
    )
    (tmp_path / "plantnet300K_metadata.csv").write_text(
        "species_id,PN_observation_id,organ,author,license,split,PN_hash\n"
        "0,obs10,flower,Author A,cc-by-sa,train,abc123\n"
        "0,obs10,leaf,Author A,cc-by-nc,train,def456\n",
        encoding="utf-8",
    )

    report = DatasetInspector().inspect_metadata(
        "PlantNet_300K_v2",
        tmp_path,
        default_category="flowers",
    )
    assert report.total_records == 2
    assert report.valid_taxonomy_records == 2
    assert report.species_counts == {"Hibiscus rosa-sinensis": 2}
    assert report.records_with_group_id == 2
    assert report.licence_counts == {"cc-by-sa": 1, "cc-by-nc": 1}


def test_inspect_cub_flags_missing_scientific_names(tmp_path: Path) -> None:
    (tmp_path / "classes.txt").write_text("1 001.Mock_Bird\n", encoding="utf-8")
    (tmp_path / "images.txt").write_text("1 001.Mock_Bird/mock_001.jpg\n", encoding="utf-8")
    (tmp_path / "image_class_labels.txt").write_text("1 1\n", encoding="utf-8")

    report = DatasetInspector().inspect_metadata("CUB_200_2011", tmp_path)
    assert report.total_records == 1
    # CUB ships common names only; inspector must NOT invent scientific names.
    assert report.valid_taxonomy_records == 0
    assert report.invalid_or_unidentified_records == 1


def test_inspect_caltech_camera_traps_preserves_group_ids(tmp_path: Path) -> None:
    cct_json = tmp_path / "mock_cct.json"
    cct_json.write_text(
        json.dumps(
            {
                "categories": [{"id": 1, "name": "deer", "scientific_name": "Axis axis"}],
                "images": [
                    {"id": "img1", "file_name": "cam1/001.jpg", "location": "cam_01", "seq_id": "seq_9", "date_captured": "2026-01-01"}
                ],
                "annotations": [{"image_id": "img1", "category_id": 1}],
            }
        ),
        encoding="utf-8",
    )
    inspector = DatasetInspector()
    records = inspector.load_records("Caltech_Camera_Traps", cct_json)
    assert len(records) == 1
    assert records[0].collection_or_recording_id == "loc:cam_01|seq:seq_9"
    assert records[0].licence == "CDLA-Permissive-1.0"
