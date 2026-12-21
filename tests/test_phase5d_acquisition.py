"""Offline unit tests for Phase 5D controlled camera-trap and habitat acquisition."""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

from src.dataset.phase5d_acquisition import _inspect_camtrap_dp_zip
from src.utils.path_manager import PathManager

EXPECTED_PHASE5D_OUTPUTS = [
    "datasets/metadata/phase5d_acquisition_manifest.csv",
    "datasets/reports/phase5d_camera_trap_acquisition_report.csv",
    "datasets/reports/phase5d_habitat_acquisition_report.csv",
    "datasets/metadata/phase5d_licence_audit.csv",
    "datasets/metadata/phase5d_duplicate_audit.csv",
    "datasets/reports/phase5d_access_failures.csv",
    "datasets/metadata/phase5d_camera_trap_coverage_update.csv",
    "datasets/reports/phase5d_acquisition_report.json",
    "datasets/reports/phase5d_acquisition_report.md",
]


def test_inspect_camtrap_dp_zip_counts_media_and_urls(tmp_path: Path) -> None:
    zp = tmp_path / "ct.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("datapackage.json", json.dumps({"name": "demo", "licenses": [{"name": "CC-BY-4.0"}]}))
        zf.writestr("deployments.csv", "deploymentID\nd1\n")
        zf.writestr("observations.csv", "observationID\no1\no2\n")
        zf.writestr("media.csv", "mediaID,filePath\nm1,https://example.org/a.jpg\nm2,local/b.jpg\n")
    info = _inspect_camtrap_dp_zip(zp)
    assert info["valid_zip"] is True
    assert info["deployment_rows"] == 1
    assert info["observation_rows"] == 2
    assert info["media_rows"] == 2
    assert info["media_with_http_url"] == 1


def test_phase5d_deliverables_budget_and_policies() -> None:
    pm = PathManager.from_root()
    for rel in EXPECTED_PHASE5D_OUTPUTS:
        p = pm.root / rel
        assert p.exists(), f"Missing deliverable: {rel}"
        assert p.stat().st_size > 20, f"Empty deliverable: {rel}"

    rep = json.loads((pm.reports_dir / "phase5d_acquisition_report.json").read_text(encoding="utf-8"))
    assert rep["within_50mb_budget"] is True
    assert rep["total_mb"] <= 50.0
    assert rep["cdla_downloaded"] == 0
    assert rep["videos_downloaded"] == 0
    assert rep["duplicates_found"] == 0

    with (pm.metadata_dir / "phase5d_acquisition_manifest.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == rep["valid_files_acquired"]
    assert all((pm.root / r["relative_path"]).exists() for r in rows)
    assert all(r["validation_status"] == "valid" for r in rows)
    assert all(len(r["sha256"]) == 64 for r in rows)
    assert all("cdla" not in r["licence"].lower() for r in rows)
