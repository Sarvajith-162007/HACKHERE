"""Unit tests for species selection, YAML config loading, dry-run downloader, and splitting."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image
import pytest

from src.dataset.dataset_downloader import SelectiveDownloader
from src.dataset.dataset_inspector import MetadataRecord
from src.dataset.dataset_selector import (
    SpeciesRequest,
    load_selection_plans,
    select_records,
    write_download_manifest,
)
from src.preprocessing.dataset_splitter import split_kingdom_records
from src.utils.path_manager import PathManager


def _make_mock_records() -> list[MetadataRecord]:
    records: list[MetadataRecord] = []
    for i in range(6):
        records.append(
            MetadataRecord(
                dataset_source="iNaturalist_2021",
                original_image_id=f"pavo_{i}",
                kingdom="animals",
                biological_category="birds",
                scientific_name="Pavo cristatus",
                common_name="Indian Peafowl",
                source_url_or_path=f"mock/pavo_{i}.jpg",
                licence="CC-BY" if i % 2 == 0 else "CC-BY-NC",
                collection_or_recording_id=f"obs_pavo_{i // 2}",
            )
        )
    for i in range(4):
        records.append(
            MetadataRecord(
                dataset_source="iNaturalist_2021",
                original_image_id=f"corvus_{i}",
                kingdom="animals",
                biological_category="birds",
                scientific_name="Corvus splendens",
                common_name="House Crow",
                source_url_or_path=f"mock/corvus_{i}.jpg",
                licence="CC0",
                collection_or_recording_id=f"obs_corvus_{i}",
            )
        )
    # Invalid / unidentified label must never be selected.
    records.append(
        MetadataRecord(
            dataset_source="iNaturalist_2021",
            original_image_id="unknown_1",
            kingdom="animals",
            biological_category="birds",
            scientific_name="Unknown sp.",
            common_name="Mystery Bird",
            source_url_or_path="mock/unknown_1.jpg",
            licence="CC0",
        )
    )
    # Unselected species must not leak into manifest.
    records.append(
        MetadataRecord(
            dataset_source="iNaturalist_2021",
            original_image_id="other_1",
            kingdom="animals",
            biological_category="birds",
            scientific_name="Passer domesticus",
            common_name="House Sparrow",
            source_url_or_path="mock/sparrow_1.jpg",
            licence="CC0",
        )
    )
    return records


def test_select_records_enforces_species_filter_and_max_images() -> None:
    records = _make_mock_records()
    result = select_records(
        records=records,
        species_requests=[
            SpeciesRequest(scientific_name="Pavo cristatus", max_images=3),
            SpeciesRequest(scientific_name="Corvus splendens", max_images=2),
        ],
        random_seed=42,
    )

    assert len(result.manifest_rows) == 5
    by_sp: dict[str, int] = {}
    for row in result.manifest_rows:
        by_sp[row["species_id"]] = by_sp.get(row["species_id"], 0) + 1
        assert row["target_relative_path"].startswith(f"datasets/animals/birds/{row['species_id']}/image_")

    assert by_sp == {"pavo_cristatus": 3, "corvus_splendens": 2}
    assert result.skipped_invalid_taxonomy == 1
    assert result.skipped_unselected_species == 1
    assert result.capped_by_limit == {"Pavo cristatus": 3, "Corvus splendens": 2}


def test_select_records_licence_filter() -> None:
    records = _make_mock_records()
    result = select_records(
        records=records,
        species_requests=[SpeciesRequest(scientific_name="Pavo cristatus", max_images=10)],
        require_licence_in=["CC-BY"],
        random_seed=42,
    )
    # CC-BY-NC must be strictly excluded when only CC-BY is allowed.
    assert len(result.manifest_rows) == 3
    assert all(r["licence"] == "CC-BY" for r in result.manifest_rows)
    assert result.skipped_licence_filtered == 3


def test_load_selection_plans_respects_enabled_flag(tmp_path: Path) -> None:
    cfg = tmp_path / "sel.yaml"
    cfg.write_text(
        "default_max_images: 50\n"
        "selections:\n"
        "  - enabled: false\n"
        "    dataset_name: iNaturalist_2021\n"
        "    kingdom: animals\n"
        "    category: birds\n"
        "    species:\n"
        "      - scientific_name: Pavo cristatus\n"
        "        max_images: 10\n",
        encoding="utf-8",
    )
    assert load_selection_plans(cfg, include_disabled=False) == []
    plans = load_selection_plans(cfg, include_disabled=True)
    assert len(plans) == 1
    assert plans[0].species_requests[0].max_images == 10


def test_hard_limit_enforced_in_selector() -> None:
    records = _make_mock_records()
    with pytest.raises(ValueError, match="exceeds hard limit"):
        select_records(
            records=records,
            species_requests=[SpeciesRequest(scientific_name="Pavo cristatus", max_images=99999)],
            hard_max_images=500,
        )


def test_downloader_dry_run_local_copy_resumable_and_failure_logging(tmp_path: Path) -> None:
    pm = PathManager.from_root(tmp_path)
    pm.ensure_core_dirs()

    # Create one valid local source image inside tmp_path.
    src_dir = tmp_path / "sample_src"
    src_dir.mkdir()
    good_img = src_dir / "good.jpg"
    Image.new("RGB", (128, 128), color=(30, 120, 60)).save(good_img, format="JPEG")

    missing_img = src_dir / "missing.jpg"

    manifest_rows = [
        {
            "manifest_id": "m1",
            "image_id": "pavo_cristatus_000001",
            "dataset_source": "iNaturalist_2021",
            "original_image_id": "orig_1",
            "kingdom": "animals",
            "biological_category": "birds",
            "species_id": "pavo_cristatus",
            "scientific_name": "Pavo cristatus",
            "common_name": "Indian Peafowl",
            "source_url_or_path": str(good_img),
            "target_relative_path": "datasets/animals/birds/pavo_cristatus/image_000001.jpg",
            "licence": "CC-BY",
            "status": "pending",
        },
        {
            "manifest_id": "m2",
            "image_id": "pavo_cristatus_000002",
            "dataset_source": "iNaturalist_2021",
            "original_image_id": "orig_2",
            "kingdom": "animals",
            "biological_category": "birds",
            "species_id": "pavo_cristatus",
            "scientific_name": "Pavo cristatus",
            "common_name": "Indian Peafowl",
            "source_url_or_path": str(missing_img),
            "target_relative_path": "datasets/animals/birds/pavo_cristatus/image_000002.jpg",
            "licence": "CC-BY",
            "status": "pending",
        },
    ]
    write_download_manifest(manifest_rows, pm.download_manifest_csv)

    dl = SelectiveDownloader(pm, min_delay_seconds=0.0)

    # Dry-run creates no files.
    dry_summary = dl.run_manifest(dry_run=True, allow_downloads=False)
    assert dry_summary.dry_run is True
    assert dry_summary.planned_or_downloaded == 2
    assert not (tmp_path / "datasets/animals/birds/pavo_cristatus/image_000001.jpg").exists()

    # Local copy run (network downloads still disabled).
    run_summary = dl.run_manifest(dry_run=False, allow_downloads=False, allow_local_copy=True)
    assert run_summary.planned_or_downloaded == 1
    assert run_summary.failed == 1
    assert (tmp_path / "datasets/animals/birds/pavo_cristatus/image_000001.jpg").exists()

    # Re-running skips existing valid image (resumable).
    rerun_summary = dl.run_manifest(dry_run=False, allow_downloads=False, allow_local_copy=True)
    assert rerun_summary.skipped_existing_valid == 1
    assert rerun_summary.failed == 1

    # Failure must be logged to failed_downloads.csv (never silently discarded).
    with pm.failed_downloads_csv.open("r", encoding="utf-8", newline="") as fh:
        failed_rows = list(csv.DictReader(fh))
    assert len(failed_rows) >= 1
    assert failed_rows[0]["original_image_id"] == "orig_2"
    assert failed_rows[0]["error_type"] == "local_file_missing"


def test_grouped_splitter_prevents_leakage_and_reports_insufficient_species() -> None:
    records: list[dict[str, str]] = []
    # Species A: 12 images across 6 distinct groups (2 per group).
    for g in range(6):
        for k in range(2):
            records.append(
                {
                    "image_id": f"a_{g}_{k}",
                    "relative_image_path": f"datasets/animals/birds/sp_a/image_{g}_{k}.jpg",
                    "kingdom": "animals",
                    "biological_category": "birds",
                    "species_id": "sp_a",
                    "scientific_name": "Pavo cristatus",
                    "collection_or_recording_id": f"obs_{g}",
                    "validation_status": "valid",
                }
            )
    # Species B: only 3 images (insufficient for split).
    for i in range(3):
        records.append(
            {
                "image_id": f"b_{i}",
                "relative_image_path": f"datasets/animals/birds/sp_b/image_{i}.jpg",
                "kingdom": "animals",
                "biological_category": "birds",
                "species_id": "sp_b",
                "scientific_name": "Corvus splendens",
                "collection_or_recording_id": f"obs_b_{i}",
                "validation_status": "valid",
            }
        )

    splits, report = split_kingdom_records(
        records,
        kingdom="animals",
        train_ratio=0.70,
        validation_ratio=0.15,
        test_ratio=0.15,
        min_images_per_species=10,
        min_train_images_per_species=7,
    )
    assert report.leakage_check_passed is True
    assert report.total_eligible_images == 15
    assert report.train_count + report.validation_count + report.test_count == 15
    assert any(item["species_id"] == "sp_b" for item in report.insufficient_species)

    # Confirm no observation group appears in more than one split.
    seen: dict[str, str] = {}
    for split_name, rows in splits.items():
        for r in rows:
            gid = r["group_id"]
            if gid in seen:
                assert seen[gid] == split_name
            seen[gid] = split_name
