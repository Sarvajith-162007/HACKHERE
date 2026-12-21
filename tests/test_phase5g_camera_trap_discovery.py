"""Offline unit tests for Phase 5G alternative camera-trap image dataset discovery."""

from __future__ import annotations

import csv
import json

from src.utils.path_manager import PathManager

EXPECTED_PHASE5G_OUTPUTS = [
    "datasets/metadata/phase5g_camera_trap_source_inventory.csv",
    "datasets/metadata/phase5g_licence_verification.csv",
    "datasets/reports/phase5g_image_availability_report.csv",
    "datasets/metadata/phase5g_species_geography_coverage.csv",
    "datasets/reports/phase5g_acquisition_recommendation.md",
    "datasets/reports/phase5g_report.json",
]


def test_phase5g_deliverables_and_strict_licence_enforcement() -> None:
    pm = PathManager.from_root()
    for rel in EXPECTED_PHASE5G_OUTPUTS:
        p = pm.root / rel
        assert p.exists(), f"Missing deliverable: {rel}"
        assert p.stat().st_size > 40, f"Empty deliverable: {rel}"

    rep = json.loads((pm.reports_dir / "phase5g_report.json").read_text(encoding="utf-8"))
    assert rep["discovery_only"] is True
    assert rep["archives_downloaded"] == 0
    assert rep["verified_http_200_jpeg_repos_count"] == 5

    with (pm.metadata_dir / "phase5g_camera_trap_source_inventory.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 12
    for r in rows:
        if r["status"].startswith("approved_"):
            assert any(ok in r["dataset_licence"] for ok in ("CC0", "CC-BY 4.0", "CC-BY-SA"))
            assert "NC" not in r["dataset_licence"]
            assert "CDLA" not in r["dataset_licence"]
            assert r["readme_nc_conflict"] == "false"
