"""Offline tests for Phase 5H controlled WildINTEL Camtrap DP acquisition."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.dataset.phase5h_wildintel_acquisition import (
    build_joined_records,
    default_phase5h_root,
    select_stratified_sample,
    verify_datapackage_licences,
)


def test_verify_datapackage_licences_requires_both_data_and_media_approved() -> None:
    good = {
        "project": {"id": "34", "title": "DONA_24"},
        "licenses": [
            {"name": "CC-BY-4.0", "path": "https://creativecommons.org/licenses/by/4.0/", "scope": "data"},
            {"name": "CC-BY-4.0", "path": "https://creativecommons.org/licenses/by/4.0/", "scope": "media"},
        ],
    }
    res_good = verify_datapackage_licences(good)
    assert res_good["verified"] is True

    missing_media = {
        "project": {"id": "34", "title": "DONA_24"},
        "licenses": [{"name": "CC-BY-4.0", "scope": "data"}],
    }
    assert verify_datapackage_licences(missing_media)["verified"] is False

    nc_media = {
        "project": {"id": "34", "title": "DONA_24"},
        "licenses": [
            {"name": "CC-BY-4.0", "scope": "data"},
            {"name": "CC-BY-NC-4.0", "scope": "media"},
        ],
    }
    assert verify_datapackage_licences(nc_media)["verified"] is False

    cdla_data = {
        "project": {"id": "34", "title": "DONA_24"},
        "licenses": [
            {"name": "CDLA-Permissive-1.0", "scope": "data"},
            {"name": "CC0-1.0", "scope": "media"},
        ],
    }
    assert verify_datapackage_licences(cdla_data)["verified"] is False


def test_build_joined_records_enforces_1_to_1_and_public_jpeg() -> None:
    deps = [{"deploymentID": "d1", "locationID": "loc1", "locationName": "Test", "latitude": "37.0", "longitude": "-6.4"}]
    media = [
        {"mediaID": "m1", "deploymentID": "d1", "fileName": "a.JPEG", "filePublic": "true", "fileMediatype": "image/jpeg", "timestamp": "2020-10-24T13:00:00+0000"},
        {"mediaID": "m2", "deploymentID": "d1", "fileName": "b.JPEG", "filePublic": "false", "fileMediatype": "image/jpeg", "timestamp": "2020-10-24T14:00:00+0000"},
        {"mediaID": "m3", "deploymentID": "d1", "fileName": "c.mp4", "filePublic": "true", "fileMediatype": "video/mp4", "timestamp": "2020-10-24T15:00:00+0000"},
    ]
    obs = [
        {"observationID": "o1", "mediaID": "m1", "eventID": "e1", "observationType": "animal", "scientificName": "Sus scrofa", "count": "2"},
        {"observationID": "o2", "mediaID": "m2", "eventID": "e2", "observationType": "human", "scientificName": "Homo sapiens", "count": "1"},
        {"observationID": "o3", "mediaID": "m3", "eventID": "e3", "observationType": "animal", "scientificName": "Sus scrofa", "count": "1"},
    ]
    checksums = {"images/a.JPEG": "abc123", "images/b.JPEG": "def456", "images/c.mp4": "ghi789"}
    joined = build_joined_records(deps, media, obs, checksums)
    assert len(joined) == 1
    assert joined[0]["mediaID"] == "m1"

    # Missing observation must fail loudly
    with pytest.raises(ValueError):
        build_joined_records(deps, media[:1], [], checksums)

    # Missing checksum must fail loudly
    with pytest.raises(ValueError):
        build_joined_records(deps, media[:1], obs[:1], {})


def test_select_stratified_sample_is_deterministic_and_event_diverse() -> None:
    records = []
    for i in range(10):
        records.append({
            "mediaID": f"m{i:02d}",
            "fileName": f"img_{i:02d}.JPEG",
            "eventID": f"ev{i % 4}",
            "observationType": "animal",
            "scientificName": "Sus scrofa",
            "count": "2" if i % 3 == 0 else "1",
            "utc_lighting_estimate": "daytime_estimate_utc" if i % 2 == 0 else "night_estimate_utc",
        })
    records.append({
        "mediaID": "rare1",
        "fileName": "rare.JPEG",
        "eventID": "ev_rare",
        "observationType": "animal",
        "scientificName": "Herpestes ichneumon",
        "count": "1",
        "utc_lighting_estimate": "daytime_estimate_utc",
    })
    quotas = [("animal", "Herpestes ichneumon", 1), ("animal", "Sus scrofa", 4)]
    s1 = select_stratified_sample(records, quotas=quotas, max_images=5, seed=42)
    s2 = select_stratified_sample(records, quotas=quotas, max_images=5, seed=42)
    assert [r["mediaID"] for r in s1] == [r["mediaID"] for r in s2]
    assert len(s1) == 5
    assert s1[0]["mediaID"] == "rare1"
    # The 4 Sus scrofa picks must come from 4 distinct events
    sus_events = {r["eventID"] for r in s1 if r["scientificName"] == "Sus scrofa"}
    assert len(sus_events) == 4


def test_phase5h_real_acquisition_integrity() -> None:
    base = default_phase5h_root()
    report_path = base / "reports" / "phase5h_acquisition_report.json"
    if not report_path.exists():
        pytest.skip("Phase 5H acquisition has not been executed yet.")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    for rel in report["outputs"]:
        assert (Path.cwd() / rel).exists(), f"Missing deliverable: {rel}"

    assert report["licence_verification"]["verified"] is True
    assert report["licence_verification"]["scopes"]["data"]["normalized"] == "CC-BY"
    assert report["licence_verification"]["scopes"]["media"]["normalized"] == "CC-BY"

    counts = report["counts"]
    assert counts["selected"] == 100
    assert counts["valid_jpegs"] == 100
    assert counts["invalid_jpegs"] == 0
    assert counts["failed"] == 0
    assert counts["upstream_sha256_verified"] == 100
    assert counts["cross_phase3_duplicates"] == 0
    assert counts["videos_downloaded"] == 0
    assert counts["resizing_or_reencoding_performed"] is False

    geo = report["geographic_separation"]
    assert geo["country"] == "Spain"
    assert geo["mixed_with_india_wg"] is False
    assert geo["mixed_with_poomale"] is False

    # Reconcile disk images 1:1 with manifest & licence audit
    disk_images = sorted(p.name for p in (base / "images").iterdir() if p.is_file())
    assert len(disk_images) == 100
    assert all(name.lower().endswith((".jpg", ".jpeg")) for name in disk_images)

    with (base / "manifests" / "phase5h_acquisition_manifest.csv").open(encoding="utf-8", newline="") as fh:
        manifest_rows = list(csv.DictReader(fh))
    assert len(manifest_rows) == 100
    assert sorted(r["original_filename"] for r in manifest_rows) == disk_images
    assert all(r["checksum_verified"] == "True" for r in manifest_rows)
    assert all(r["licence_data"] == "CC-BY 4.0" and r["licence_media"] == "CC-BY 4.0" for r in manifest_rows)

    with (base / "manifests" / "phase5h_licence_audit.csv").open(encoding="utf-8", newline="") as fh:
        lic_rows = list(csv.DictReader(fh))
    assert len(lic_rows) == 100
    assert all(r["licence_status"] == "approved_CC-BY-4.0" for r in lic_rows)
