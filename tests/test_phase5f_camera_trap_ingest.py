"""Offline unit tests for Phase 5F safe camera-trap extraction, licence audit & integrity."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

from PIL import Image

from src.dataset.phase5f_camera_trap_ingest import (
    find_incoming_packages,
    inspect_zip_safety,
    normalize_phase5f_licence,
    run_phase5f_pipeline,
)
from src.utils.path_manager import PathManager

EXPECTED_PHASE5F_OUTPUTS = [
    "datasets/reports/phase5f_package_inspection_report.md",
    "datasets/metadata/phase5f_camera_trap_manifest.csv",
    "datasets/reports/phase5f_excluded_records.csv",
    "datasets/metadata/phase5f_licence_audit.csv",
    "datasets/metadata/phase5f_species_coverage.csv",
    "datasets/metadata/phase5f_geographic_coverage.csv",
    "datasets/reports/phase5f_metadata_quality_report.json",
    "datasets/reports/phase5f_acquisition_report.md",
    "datasets/reports/phase5f_acquisition_report.json",
]


def _make_jpeg_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=color).save(buf, format="JPEG")
    return buf.getvalue()


def test_normalize_phase5f_licence_strict() -> None:
    assert normalize_phase5f_licence("CC0") == ("accepted", "CC0")
    assert normalize_phase5f_licence("https://creativecommons.org/licenses/by/4.0/") == ("accepted", "CC-BY")
    assert normalize_phase5f_licence("CC-BY-SA 4.0") == ("accepted", "CC-BY-SA")
    assert normalize_phase5f_licence("CC-BY-NC 4.0")[0] == "excluded"
    assert normalize_phase5f_licence("CC-BY-NC-SA 4.0")[0] == "excluded"
    assert normalize_phase5f_licence("CC-BY-ND 4.0")[0] == "excluded"
    assert normalize_phase5f_licence("CDLA-Permissive-1.0")[0] == "excluded"
    assert normalize_phase5f_licence("All Rights Reserved")[0] == "excluded"
    assert normalize_phase5f_licence("")[0] == "excluded"


def test_inspect_zip_safety_blocks_traversal_exec_and_skips_videos(tmp_path: Path) -> None:
    bad_zip = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../../evil.jpg", b"nope")
        zf.writestr("run.exe", b"MZ")
        zf.writestr("ok.jpg", _make_jpeg_bytes((10, 20, 30)))
        zf.writestr("clip.mp4", b"video")
    audit = inspect_zip_safety(bad_zip)
    assert audit["safe_to_extract"] is False
    assert any("unsafe_path" in i for i in audit["issues"])
    assert any("executable_blocked" in i for i in audit["issues"])
    assert "clip.mp4" in audit["video_members_skipped"]


def test_find_incoming_packages_ignores_readme(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("instructions", encoding="utf-8")
    assert find_incoming_packages(tmp_path) == []


def test_pipeline_extracts_valid_routes_unlabelled_excludes_nc_and_quarantines_corrupt(tmp_path: Path) -> None:
    # Prepare isolated tmp_path project skeleton
    (tmp_path / "datasets" / "metadata").mkdir(parents=True, exist_ok=True)
    (tmp_path / "datasets" / "reports").mkdir(parents=True, exist_ok=True)
    inc = tmp_path / "datasets" / "phase5e" / "camera_trap" / "incoming"
    inc.mkdir(parents=True, exist_ok=True)

    zp = inc / "wi_mock_export.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr(
            "projects.csv",
            "project_id,project_name,data_use_license\n"
            "p_ok,Nilgiris Open,CC-BY 4.0\n"
            "p_nc,Restricted NC,CC-BY-NC 4.0\n",
        )
        zf.writestr(
            "images.csv",
            "project_id,image_id,filename,genus,species,common_name,is_blank,timestamp,country,deployment_id,sequence_id,camera_mode,day_night\n"
            "p_ok,img1,tiger.jpg,Panthera,tigris,Tiger,0,2026-01-01T21:00:00Z,India,dep1,seq1,infrared,night\n"
            "p_ok,img2,unknown.jpg,,,,0,2026-01-02T07:00:00Z,India,dep1,seq2,rgb,day\n"
            "p_ok,img3,corrupt.jpg,Axis,axis,Chital,0,2026-01-02T08:00:00Z,India,dep1,seq3,rgb,day\n"
            "p_nc,img4,nc_deer.jpg,Axis,axis,Chital,0,2026-01-02T09:00:00Z,India,dep2,seq4,rgb,day\n"
            "p_ok,img5,dup_tiger.jpg,Panthera,tigris,Tiger,0,2026-01-01T21:00:05Z,India,dep1,seq1,infrared,night\n",
        )
        t_bytes = _make_jpeg_bytes((20, 80, 140))
        zf.writestr("tiger.jpg", t_bytes)
        zf.writestr("unknown.jpg", _make_jpeg_bytes((150, 100, 50)))
        zf.writestr("corrupt.jpg", b"NOT_AN_IMAGE")
        zf.writestr("nc_deer.jpg", _make_jpeg_bytes((40, 40, 40)))
        zf.writestr("dup_tiger.jpg", t_bytes)
        zf.writestr("ignore_video.mp4", b"fakevideo")

    res = run_phase5f_pipeline(root_dir=tmp_path, incoming_override=inc)
    assert res["status"] == "packages_processed"
    assert res["total_images_acquired_accepted"] == 2  # tiger + dup_tiger (flagged, not silently deleted!)
    assert res["total_images_acquired_unlabelled"] == 1  # unknown.jpg preserved separately!
    assert res["total_excluded_or_quarantined"] == 2  # nc_deer + corrupt
    assert res["videos_acquired"] == 0

    with (tmp_path / "datasets" / "metadata" / "phase5f_camera_trap_manifest.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    dup_flags = {r["original_filename"]: r["duplicate_status"] for r in rows}
    assert sorted([dup_flags["tiger.jpg"], dup_flags["dup_tiger.jpg"]]) == ["exact_duplicate", "unique"]
    assert dup_flags["unknown.jpg"] == "unique"


def test_real_project_phase5f_poomale_metadata_extracted_honestly() -> None:
    pm = PathManager.from_root()
    for rel in EXPECTED_PHASE5F_OUTPUTS:
        p = pm.root / rel
        assert p.exists(), f"Missing deliverable: {rel}"
        assert p.stat().st_size > 10, f"Empty deliverable: {rel}"

    rep = json.loads((pm.reports_dir / "phase5f_acquisition_report.json").read_text(encoding="utf-8"))
    assert rep["status"] == "metadata_extracted_image_binaries_not_embedded"
    assert rep["project_id"] == "2006208"
    assert rep["project_name"] == "Poomale"
    assert rep["metadata_files_extracted"] == 7
    assert rep["total_metadata_rows"] == 1650
    assert rep["total_images_verified_on_disk"] == 0
    assert rep["total_excluded_or_quarantined"] == 8
    assert rep["videos_acquired"] == 0
    assert rep["cdla_acquired"] == 0
    assert rep["non_commercial_acquired"] == 0
    assert rep["protected_assets_modified"] is False

    # Confirm extracted CSVs/PDFs exist and sensitive coordinates are NOT in public manifest
    with (pm.metadata_dir / "phase5f_camera_trap_manifest.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1650
    assert all(r["licence"] == "CC0" for r in rows)
    assert all(r["coordinates_masked_for_public"] == "true" for r in rows)
    assert "latitude" not in rows[0] and "longitude" not in rows[0]
