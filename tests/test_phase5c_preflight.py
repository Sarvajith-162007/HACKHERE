"""Offline unit tests for Phase 5C camera-trap discovery and habitat data pre-flight."""

from __future__ import annotations

import csv
import json

from src.dataset.phase5c_preflight import VALID_DECISIONS
from src.utils.path_manager import PathManager

EXPECTED_PHASE5C_OUTPUTS = [
    "datasets/metadata/phase5c_camera_trap_master_inventory.csv",
    "datasets/metadata/phase5c_camera_trap_licence_audit.csv",
    "datasets/metadata/phase5c_camera_trap_coverage_matrix.csv",
    "datasets/metadata/phase5c_habitat_dataset_inventory.csv",
    "datasets/metadata/phase5c_habitat_licence_audit.csv",
    "datasets/reports/phase5c_dataset_size_access_report.csv",
    "datasets/metadata/phase5c_existing_dataset_overlap_report.csv",
    "datasets/reports/phase5c_priority_acquisition_plan.md",
    "datasets/reports/phase5c_discovery_report.json",
    "datasets/reports/phase5c_discovery_report.md",
]


def test_phase5c_all_10_deliverables_and_policies() -> None:
    pm = PathManager.from_root()
    for rel in EXPECTED_PHASE5C_OUTPUTS:
        p = pm.root / rel
        assert p.exists(), f"Missing deliverable: {rel}"
        assert p.stat().st_size > 40, f"Empty deliverable: {rel}"

    rep = json.loads((pm.reports_dir / "phase5c_discovery_report.json").read_text(encoding="utf-8"))
    assert rep["preflight_only"] is True
    assert rep["large_files_downloaded"] == 0

    with (pm.metadata_dir / "phase5c_camera_trap_master_inventory.csv").open("r", encoding="utf-8", newline="") as fh:
        ct_rows = list(csv.DictReader(fh))
    assert len(ct_rows) >= 12
    for r in ct_rows:
        assert r["decision"] in VALID_DECISIONS
        # CDLA must stay on hold pending explicit approval
        if "cdla" in r["dataset_licence"].lower():
            assert r["decision"] == "Requires explicit licence approval"
        if r["commercial_reuse"] == "no_non_commercial":
            assert r["decision"] == "Unsuitable"

    with (pm.metadata_dir / "phase5c_habitat_dataset_inventory.csv").open("r", encoding="utf-8", newline="") as fh:
        hab_rows = list(csv.DictReader(fh))
    assert len(hab_rows) >= 18
    for r in hab_rows:
        assert r["decision"] in VALID_DECISIONS
        if "hydrosheds" in r["licence"].lower():
            assert r["decision"] == "Requires explicit licence approval"
        if r["commercial_reuse"] == "no_non_commercial":
            assert r["decision"] == "Unsuitable"
