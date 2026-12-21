"""Offline unit tests for Phase 5B Western Ghats geospatial and environmental acquisition."""

from __future__ import annotations

import csv
import json
import struct
from pathlib import Path

from src.dataset.phase5b_acquisition import inspect_tiff_header
from src.utils.path_manager import PathManager

EXPECTED_PHASE5B_OUTPUTS = [
    "datasets/metadata/phase5b_dataset_manifest.csv",
    "datasets/metadata/phase5b_geospatial_coverage.csv",
    "datasets/metadata/phase5b_environmental_coverage.csv",
    "datasets/metadata/phase5b_licence_audit.csv",
    "datasets/reports/phase5b_download_report.csv",
    "datasets/metadata/phase5b_duplicate_audit.csv",
    "datasets/reports/phase5b_acquisition_failures.csv",
    "datasets/reports/phase5b_acquisition_report.json",
    "datasets/reports/phase5b_acquisition_report.md",
]


def test_inspect_tiff_header_minimal_and_invalid(tmp_path: Path) -> None:
    # Build minimal valid little-endian classic TIFF header with width=120, height=80
    p = tmp_path / "mini.tif"
    hdr = b"II" + struct.pack("<HI", 42, 8)
    entries = struct.pack("<H", 2)
    entries += struct.pack("<HHII", 256, 3, 1, 120)
    entries += struct.pack("<HHII", 257, 3, 1, 80)
    entries += struct.pack("<I", 0)
    p.write_bytes(hdr + entries)
    info = inspect_tiff_header(p)
    assert info["valid"] is True
    assert info["width"] == 120
    assert info["height"] == 80

    bad = tmp_path / "bad.tif"
    bad.write_bytes(b"HTMLERROR")
    assert inspect_tiff_header(bad)["valid"] is False


def test_phase5b_deliverables_budget_and_integrity() -> None:
    pm = PathManager.from_root()
    for rel in EXPECTED_PHASE5B_OUTPUTS:
        p = pm.root / rel
        assert p.exists(), f"Missing deliverable: {rel}"
        assert p.stat().st_size > 20, f"Empty deliverable: {rel}"

    rep = json.loads((pm.reports_dir / "phase5b_acquisition_report.json").read_text(encoding="utf-8"))
    assert rep["within_50mb_budget"] is True
    assert rep["total_mb"] <= 50.0
    assert rep["videos_downloaded"] == 0
    assert rep["cdla_downloaded"] == 0
    assert rep["duplicates_found"] == 0

    with (pm.metadata_dir / "phase5b_dataset_manifest.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == rep["total_files_valid"]
    assert all((pm.root / r["relative_path"]).exists() for r in rows)
    assert all(r["validation_status"] == "valid" for r in rows)
    assert all(len(r["sha256"]) == 64 for r in rows)
    assert all(
        any(tok in r["licence"].lower() for tok in ("cc-by", "cc0", "public domain", "copernicus open access"))
        for r in rows
    )
    assert (pm.datasets_dir / "phase5b" / "terrain").exists()
    assert (pm.datasets_dir / "phase5b" / "forest_habitat").exists()
    assert (pm.datasets_dir / "phase5b" / "environmental").exists()
    assert (pm.datasets_dir / "phase5b" / "aquatic").exists()
    assert (pm.datasets_dir / "phase5b" / "metadata").exists()
