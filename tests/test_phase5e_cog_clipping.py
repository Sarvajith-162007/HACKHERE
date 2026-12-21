"""Offline unit tests for Phase 5E AOI-clipped habitat outputs and camera-trap intake."""

from __future__ import annotations

import csv
import json

from src.utils.path_manager import PathManager

EXPECTED_PHASE5E_OUTPUTS = [
    "datasets/reports/phase5e_aoi_definition.md",
    "datasets/metadata/phase5e_geospatial_manifest.csv",
    "datasets/metadata/phase5e_clipping_validation.csv",
    "datasets/metadata/phase5e_licence_audit.csv",
    "datasets/reports/phase5e_camera_trap_intake_readme.md",
    "datasets/reports/phase5e_acquisition_report.json",
    "datasets/reports/phase5e_acquisition_report.md",
]


def test_phase5e_deliverables_budget_and_validation() -> None:
    pm = PathManager.from_root()
    for rel in EXPECTED_PHASE5E_OUTPUTS:
        p = pm.root / rel
        assert p.exists(), f"Missing deliverable: {rel}"
        assert p.stat().st_size > 40, f"Empty deliverable: {rel}"

    assert (pm.datasets_dir / "phase5e" / "camera_trap" / "incoming" / "README.md").exists()
    assert (pm.datasets_dir / "phase5e" / "metadata" / "phase5e_wg_nilgiris_aoi.geojson").exists()

    rep = json.loads((pm.reports_dir / "phase5e_acquisition_report.json").read_text(encoding="utf-8"))
    assert rep["rasterio_selfcheck"]["roundtrip_ok"] is True
    assert rep["within_50mb_budget"] is True
    assert rep["combined_mb"] <= 50.0
    assert rep["cdla_downloaded"] == 0
    assert rep["videos_downloaded"] == 0
    assert rep["clipped_files_count"] == 4

    with (pm.metadata_dir / "phase5e_geospatial_manifest.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    assert all((pm.root / r["relative_path"]).exists() for r in rows)
    assert all(len(r["sha256"]) == 64 for r in rows)
    assert all(r["licence"] == "CC-BY 4.0" for r in rows)

    with (pm.metadata_dir / "phase5e_clipping_validation.csv").open("r", encoding="utf-8", newline="") as fh:
        vrows = list(csv.DictReader(fh))
    assert len(vrows) == 4
    assert all(r["validation_status"] == "valid" for r in vrows)
    assert all(r["crs_preserved"] == "True" for r in vrows)
    assert all(r["resolution_preserved"] == "True" for r in vrows)
    assert all(r["dtype_preserved"] == "True" for r in vrows)
