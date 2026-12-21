"""Offline unit tests for Phase 5A controlled biodiversity dataset acquisition."""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

from src.dataset.phase5a_acquisition import (
    compute_hashes,
    normalize_approved_licence,
    verify_file_readability,
)
from src.utils.path_manager import PathManager

EXPECTED_PHASE5A_OUTPUTS = [
    "datasets/metadata/phase5a_acquisition_manifest.csv",
    "datasets/reports/phase5a_dataset_download_report.csv",
    "datasets/metadata/phase5a_licence_verification.csv",
    "datasets/metadata/phase5a_duplicate_audit.csv",
    "datasets/metadata/phase5a_camera_trap_coverage.csv",
    "datasets/metadata/phase5a_species_coverage_update.csv",
    "datasets/reports/phase5a_acquisition_failures.csv",
    "datasets/reports/phase5a_acquisition_report.json",
    "datasets/reports/phase5a_acquisition_report.md",
]


def test_normalize_approved_licence_strict() -> None:
    assert normalize_approved_licence("cc0") == "CC0"
    assert normalize_approved_licence("CC0-1.0") == "CC0"
    assert normalize_approved_licence("http://creativecommons.org/publicdomain/zero/1.0/legalcode") == "CC0"
    assert normalize_approved_licence("cc-by-4.0") == "CC-BY"
    assert normalize_approved_licence("http://creativecommons.org/licenses/by/4.0/legalcode") == "CC-BY"
    assert normalize_approved_licence("http://creativecommons.org/licenses/by-sa/4.0/") == "CC-BY-SA"
    assert normalize_approved_licence("cc-by-nc-4.0") is None
    assert normalize_approved_licence("http://creativecommons.org/licenses/by-nc-sa/4.0/") is None
    assert normalize_approved_licence("cc-by-nd-4.0") is None
    assert normalize_approved_licence("CDLA-Permissive-1.0") is None
    assert normalize_approved_licence("MIT") is None
    assert normalize_approved_licence("") is None


def test_verify_file_readability_and_hashes(tmp_path: Path) -> None:
    c = tmp_path / "sample.csv"
    c.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    ok, detail, cnt = verify_file_readability(c)
    assert ok and cnt == 2 and "csv_rows=2" in detail
    sha, md5 = compute_hashes(c)
    assert len(sha) == 64 and len(md5) == 32

    zp = tmp_path / "ok.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("hello.txt", "world")
    ok_z, _, cnt_z = verify_file_readability(zp)
    assert ok_z and cnt_z == 1

    bad_pdf = tmp_path / "bad.pdf"
    bad_pdf.write_bytes(b"NOT A PDF")
    ok_p, detail_p, _ = verify_file_readability(bad_pdf)
    assert not ok_p and "invalid_pdf" in detail_p


def test_phase5a_deliverables_budget_and_integrity() -> None:
    pm = PathManager.from_root()
    for rel in EXPECTED_PHASE5A_OUTPUTS:
        p = pm.root / rel
        assert p.exists(), f"Missing deliverable: {rel}"
        assert p.stat().st_size > 20, f"Empty deliverable: {rel}"

    rep = json.loads((pm.reports_dir / "phase5a_acquisition_report.json").read_text(encoding="utf-8"))
    assert rep["within_50mb_budget"] is True
    assert rep["total_downloaded_or_verified_mb"] <= 50.0
    assert rep["new_videos_downloaded"] == 0
    assert rep["new_camera_trap_images_downloaded"] == 0
    assert rep["new_audio_downloaded"] == 0

    with (pm.metadata_dir / "phase5a_acquisition_manifest.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == rep["total_files_valid"]
    assert all(r["licence_normalized"] in {"CC0", "CC-BY", "CC-BY-SA"} for r in rows)
    assert all((pm.root / r["relative_path"]).exists() for r in rows)
    assert all(r["validation_status"] == "valid" for r in rows)

    with (pm.metadata_dir / "phase5a_species_coverage_update.csv").open("r", encoding="utf-8", newline="") as fh:
        sp_rows = list(csv.DictReader(fh))
    assert len(sp_rows) == 22
    assert sum(int(r["phase3_images_valid_unchanged"]) for r in sp_rows) == 4245
