"""Offline tests for Phase 5J read-only baseline dataset readiness audit."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.dataset.phase5j_readiness_audit import classify_licence_policy, run_phase5j_audit

REQUIRED_DELIVERABLES = [
    "phase5j_master_dataset_inventory.csv",
    "phase5j_modality_coverage.csv",
    "phase5j_species_coverage.csv",
    "phase5j_geographic_coverage.csv",
    "phase5j_licence_and_attribution_audit.csv",
    "phase5j_duplicate_and_leakage_audit.csv",
    "phase5j_data_quality_report.json",
    "phase5j_readiness_matrix.csv",
    "phase5j_critical_gaps.md",
    "phase5j_recommendations.md",
    "phase5j_final_report.md",
]


def test_classify_licence_policy_strict() -> None:
    assert classify_licence_policy("CC0")[0] == "APPROVED_CC"
    assert classify_licence_policy("CC-BY 4.0")[0] == "APPROVED_CC"
    assert classify_licence_policy("CC-BY-SA 3.0")[0] == "APPROVED_CC"
    assert classify_licence_policy("CC-BY-NC 4.0")[0] == "FAIL_DISALLOWED"
    assert classify_licence_policy("CC-BY-ND 4.0")[0] == "FAIL_DISALLOWED"
    assert classify_licence_policy("CDLA-Permissive-1.0")[0] == "HELD_CDLA"
    assert classify_licence_policy("")[0] == "FAIL_MISSING"
    assert classify_licence_policy("EU Open Data (CC-BY 4.0 equiv.)")[0] == "APPROVED_GOV_OPEN_EQUIV"
    assert classify_licence_policy("U.S. Gov Public Domain")[0] == "APPROVED_PUBLIC_DOMAIN"


def test_phase5j_deliverables_reconciliation_and_non_destructive() -> None:
    out_dir = Path("datasets/phase5j")
    assert out_dir.exists(), "datasets/phase5j must exist"
    for fname in REQUIRED_DELIVERABLES:
        p = out_dir / fname
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty deliverable: {fname}"

    report = json.loads((out_dir / "phase5j_data_quality_report.json").read_text(encoding="utf-8"))
    assert report["read_only_audit"] is True
    assert report["models_selected_or_recommended"] is False
    assert report["phase5i_present"] is False

    # Independent counts must NEVER double-count derived MP3s
    counts = report["unique_independent_counts"]
    assert counts["general_biodiversity_images"] == 4245
    assert counts["camera_trap_images_india_wg"] == 0
    assert counts["camera_trap_images_spain_wildintel"] == 100
    assert counts["camera_trap_metadata_rows_poomale"] == 1650
    assert counts["animal_audio_originals"] == 106
    assert counts["animal_audio_mp3_derived_DO_NOT_DOUBLE_COUNT"] == 106
    assert counts["environmental_audio_background"] == 3
    assert counts["videos"] == 0

    # Verify MP3 row in master inventory has 0 independent units
    with (out_dir / "phase5j_master_dataset_inventory.csv").open(encoding="utf-8", newline="") as fh:
        master = {r["collection_id"]: r for r in csv.DictReader(fh)}
    assert master["COL_P3D_ANIMAL_AUDIO_MP3"]["unique_independent_units"] == "0"
    assert master["COL_P3_GENERAL_IMAGES"]["missing_on_disk"] == "0"
    assert master["COL_P3_P3C_ANIMAL_AUDIO_ORIG"]["missing_on_disk"] == "0"
    assert master["COL_P5H_WILDINTEL_CT_IMAGES"]["missing_on_disk"] == "0"

    # Exactly 22 shortlist species covered in species coverage CSV
    with (out_dir / "phase5j_species_coverage.csv").open(encoding="utf-8", newline="") as fh:
        sp_rows = list(csv.DictReader(fh))
    assert len(sp_rows) == 22
    assert sum(1 for r in sp_rows if r["audio_status"] == "NO_RECORDINGS_AVAILABLE_YET") == 9

    # Licence audit must explicitly reject IUCN and never silently approve disallowed licences
    with (out_dir / "phase5j_licence_and_attribution_audit.csv").open(encoding="utf-8", newline="") as fh:
        lic_rows = list(csv.DictReader(fh))
    assert any(r["policy_status"] in ("FAIL_DISALLOWED", "BLOCKED_RESTRICTED") and "IUCN" in r["collection"] for r in lic_rows)
    non_iucn = [r for r in lic_rows if "IUCN" not in r["collection"]]
    assert all(r["policy_status"] in ("APPROVED_CC", "APPROVED_GOV_OPEN_EQUIV", "APPROVED_PUBLIC_DOMAIN") for r in non_iucn)
