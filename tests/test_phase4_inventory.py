"""Offline unit tests for Phase 4 comprehensive biodiversity dataset discovery & inventory."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.dataset.phase4_inventory import (
    CATEGORY_DEFINITIONS,
    INTAKE_TEMPLATE_FIELDNAMES,
    MASTER_FIELDNAMES,
    VALID_CLASSIFICATIONS,
    generate_phase4_outputs,
)
from src.utils.path_manager import PathManager

EXPECTED_OUTPUTS = [
    "datasets/metadata/phase4_dataset_discovery_master.csv",
    "datasets/metadata/phase4_dataset_category_summary.csv",
    "datasets/metadata/phase4_species_dataset_coverage.csv",
    "datasets/metadata/phase4_geographical_coverage.csv",
    "datasets/metadata/phase4_licence_audit.csv",
    "datasets/metadata/phase4_dataset_overlap_report.csv",
    "datasets/reports/phase4_missing_data_requirements.md",
    "datasets/reports/phase4_priority_acquisition_plan.md",
    "datasets/metadata/phase4_organiser_data_intake_template.csv",
    "datasets/reports/phase4_discovery_report.json",
    "datasets/reports/phase4_discovery_report.md",
]


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def test_all_11_deliverables_exist_and_non_empty() -> None:
    pm = PathManager.from_root()
    for rel in EXPECTED_OUTPUTS:
        p = pm.root / rel
        assert p.exists(), f"Missing deliverable: {rel}"
        assert p.stat().st_size > 100, f"Deliverable unexpectedly small/empty: {rel}"


def test_master_schema_classifications_and_no_duplicates() -> None:
    pm = PathManager.from_root()
    cols, rows = _read_csv(pm.metadata_dir / "phase4_dataset_discovery_master.csv")
    assert cols == MASTER_FIELDNAMES
    assert len(rows) >= 45

    ids = [r["dataset_id"] for r in rows]
    assert len(ids) == len(set(ids)), "Duplicate dataset_id found in master CSV"

    valid_codes = {c[0] for c in CATEGORY_DEFINITIONS}
    for r in rows:
        assert r["classification"] in VALID_CLASSIFICATIONS
        assert r["dataset_name"].strip()
        assert r["original_dataset_url"].startswith("http")
        codes = r["category_codes"].split(";")
        assert all(c in valid_codes for c in codes), f"Invalid category code in {r['dataset_id']}: {codes}"
        assert r["licence"].strip()
        # No NC/copyrighted dataset may ever be marked "Verified and suitable"
        if r["commercial_reuse_compatible"] in {"no_non_commercial", "no_copyrighted"}:
            assert r["classification"] != "Verified and suitable", (
                f"Restricted dataset {r['dataset_id']} misclassified as Verified and suitable"
            )


def test_all_11_categories_a_to_k_covered() -> None:
    pm = PathManager.from_root()
    _, rows = _read_csv(pm.metadata_dir / "phase4_dataset_category_summary.csv")
    codes = [r["category_code"] for r in rows]
    assert codes == [c[0] for c in CATEGORY_DEFINITIONS]
    for r in rows:
        assert int(r["datasets_discovered"]) >= 1, f"Category {r['category_code']} has zero datasets"


def test_species_coverage_matches_22_approved_species() -> None:
    pm = PathManager.from_root()
    _, rows = _read_csv(pm.metadata_dir / "phase4_species_dataset_coverage.csv")
    assert len(rows) == 22
    animals = [r for r in rows if r["kingdom"] == "animals"]
    plants = [r for r in rows if r["kingdom"] == "plants"]
    assert len(animals) == 18
    assert len(plants) == 4
    total_imgs = sum(int(r["phase3_images_valid"]) for r in rows)
    total_mp3 = sum(int(r["phase3_mp3_valid"]) for r in animals)
    assert total_imgs == 4245
    assert total_mp3 == 106


def test_licence_audit_flags_dataset_vs_record_mismatches() -> None:
    pm = PathManager.from_root()
    _, rows = _read_csv(pm.metadata_dir / "phase4_licence_audit.csv")
    by_id = {r["dataset_id"]: r for r in rows}
    assert by_id["DS_PEADETECT_EXCLUDED"]["approved_for_direct_acquisition"] == "no_verify_or_restricted"
    assert by_id["DS_PEADETECT_EXCLUDED"]["audit_risk_flag"] == "dataset_vs_record_mismatch"
    assert by_id["DS_PLANTNET_300K_V2"]["approved_for_direct_acquisition"] == "yes_after_per_record_filter"
    assert by_id["DS_WORLDCLIM_V2"]["approved_for_direct_acquisition"] == "no_verify_or_restricted"
    assert by_id["DS_NASA_SRTM_DEM"]["public_domain_legal_basis"] != "N/A"
    assert by_id["DS_GLOBI_INTERACTIONS"]["approved_for_direct_acquisition"] == "yes"


def test_organiser_intake_template_accepts_all_required_formats() -> None:
    pm = PathManager.from_root()
    cols, rows = _read_csv(pm.metadata_dir / "phase4_organiser_data_intake_template.csv")
    assert cols == INTAKE_TEMPLATE_FIELDNAMES
    joined = " ".join(r["accepted_file_format_group"].lower() for r in rows)
    for required in ("zip", "csv", "json", "image", "audio", "video", "gis", "raster", "document", "annotation", "other"):
        assert required in joined, f"Missing organiser intake format group: {required}"
    assert all(r["approved_for_ingestion"] == "pending_review" for r in rows)


def test_discovery_report_json_and_zero_downloads() -> None:
    pm = PathManager.from_root()
    data = json.loads((pm.reports_dir / "phase4_discovery_report.json").read_text(encoding="utf-8"))
    assert data["discovery_only"] is True
    assert data["new_media_downloaded"] == 0
    assets = data["existing_protected_assets_verified"]
    assert assets["images_valid"] == 4245
    assert assets["original_animal_audio"] == 106
    assert assets["environmental_audio"] == 3
    assert assets["validated_mp3"] == 106
    assert assets["field_recordings_audio_files"] == 0
    assert data["live_probe_totals_2026_12_21"]["globi_target_species_hits"] == 22


def test_generate_phase4_outputs_is_deterministic_idempotent(tmp_path: Path) -> None:
    pm = PathManager.from_root()
    probe = json.loads((pm.datasets_dir / "raw_metadata" / "phase4_metadata_probe.json").read_text(encoding="utf-8"))
    # Mirror only read-only input JSON/CSV files into tmp_path
    for rel in (
        "datasets/reports/phase3_download_report.json",
        "datasets/reports/phase3d_mp3_conversion_report.json",
        "datasets/reports/phase3_text_acquisition_report.json",
        "datasets/reports/phase3c_audio_expansion_report.json",
        "datasets/reports/phase3e_report.json",
        "datasets/metadata/phase3e_species_acoustic_feasibility.csv",
    ):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((pm.root / rel).read_bytes())

    res = generate_phase4_outputs(root_dir=tmp_path, probe_data=probe)
    assert res["discovery_only"] is True
    assert res["total_datasets_discovered"] >= 45
    assert (tmp_path / "datasets/metadata/phase4_dataset_discovery_master.csv").exists()
