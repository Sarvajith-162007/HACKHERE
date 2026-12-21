"""Offline unit tests for Phase 3 – Step 2 resumable, policy-enforced downloader."""

from __future__ import annotations

import csv
import io
from pathlib import Path

from PIL import Image
import requests

from src.dataset.phase3_downloader import (
    TRANSIENT_ERROR_TYPES,
    Phase3Downloader,
    check_candidate_policy,
)
from src.dataset.acquisition_preview import PHASE3_CANDIDATE_HEADERS
from src.utils.path_manager import PathManager


def _jpeg_bytes(color: tuple[int, int, int] = (40, 120, 80), size: tuple[int, int] = (128, 128)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="JPEG")
    return buf.getvalue()


class _FakeResp:
    def __init__(self, content: bytes = b"", status_code: int = 200, content_type: str = "image/jpeg") -> None:
        self._content = content
        self.status_code = status_code
        self.headers = {"Content-Type": content_type}

    def iter_content(self, chunk_size: int = 65536):
        if self._content:
            yield self._content

    def __enter__(self) -> "_FakeResp":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class _FakeSession:
    def __init__(self, url_map: dict[str, _FakeResp]) -> None:
        self._map = url_map

    def get(self, url: str, stream=True, timeout=None, allow_redirects=True):
        return self._map.get(url, _FakeResp(status_code=404, content_type="text/plain"))


def _base_cand(**overrides: str) -> dict[str, str]:
    row = {h: "" for h in PHASE3_CANDIDATE_HEADERS}
    row.update(
        {
            "candidate_id": "cand_1",
            "species_id": "pavo_cristatus",
            "kingdom": "animals",
            "biological_category": "birds",
            "scientific_name": "Pavo cristatus",
            "common_name": "Indian Peafowl",
            "dataset_source": "iNaturalist_API",
            "occurrence_or_observation_id": "101",
            "original_observation_url": "https://www.inaturalist.org/observations/101",
            "basis_of_record": "HUMAN_OBSERVATION",
            "image_url": "https://inaturalist-open-data.s3.amazonaws.com/photos/1/large.jpg",
            "resolved_image_size": "large",
            "licence_raw": "cc-by",
            "licence_normalized": "CC-BY",
            "licence_status": "approved",
            "author": "Author A",
            "attribution": "(c) Author A (CC BY)",
            "attribution_source": "photo.attribution",
            "attribution_status": "present",
            "geographical_coverage": "western_ghats;india;global",
            "selected_for_preview": "yes",
        }
    )
    row.update(overrides)
    return row


def test_check_candidate_policy_blocks_all_forbidden_records() -> None:
    assert check_candidate_policy(_base_cand())[0] is True
    assert check_candidate_policy(_base_cand(licence_raw="cc0", licence_normalized="CC0", attribution="", attribution_status="not_required_cc0"))[0] is True

    assert check_candidate_policy(_base_cand(licence_raw="cc-by-nc", licence_normalized="CC-BY-NC"))[0] is False
    assert check_candidate_policy(_base_cand(basis_of_record="PRESERVED_SPECIMEN"))[0] is False
    assert check_candidate_policy(_base_cand(attribution="", attribution_status="missing_required"))[0] is False
    assert check_candidate_policy(_base_cand(image_url="https://inaturalist-open-data.s3.amazonaws.com/photos/1/square.jpg"))[0] is False
    assert check_candidate_policy(_base_cand(image_url="https://example.org/clip.mp4"))[0] is False
    assert check_candidate_policy(_base_cand(selected_for_preview="no"))[0] is False


def test_downloader_validates_dedups_logs_failures_and_resumes(tmp_path: Path) -> None:
    pm = PathManager.from_root(tmp_path)
    pm.ensure_core_dirs()

    valid_bytes = _jpeg_bytes()
    url_good = "https://example.org/good.jpg"
    url_dup = "https://example.org/dup.jpg"
    url_corrupt = "https://example.org/corrupt.jpg"
    url_404 = "https://example.org/missing.jpg"

    cand_csv = pm.metadata_dir / "phase3_candidate_images.csv"
    cands = [
        _base_cand(candidate_id="c_good", image_url=url_good),
        _base_cand(candidate_id="c_dup", image_url=url_dup),
        _base_cand(candidate_id="c_corrupt", image_url=url_corrupt),
        _base_cand(candidate_id="c_404", image_url=url_404),
        _base_cand(candidate_id="c_badlic", licence_raw="cc-by-nc", licence_normalized="CC-BY-NC"),
    ]
    with cand_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PHASE3_CANDIDATE_HEADERS)
        w.writeheader()
        w.writerows(cands)

    fake_sess = _FakeSession(
        {
            url_good: _FakeResp(content=valid_bytes),
            url_dup: _FakeResp(content=valid_bytes),
            url_corrupt: _FakeResp(content=b"not a real jpeg"),
            url_404: _FakeResp(status_code=404, content_type="text/plain"),
        }
    )

    dl = Phase3Downloader(
        pm,
        max_workers=1,
        per_host_delay_seconds=0.0,
        min_free_disk_gb=0.01,
        session=fake_sess,  # type: ignore[arg-type]
    )
    report1 = dl.run(candidate_csv=cand_csv)

    assert report1["total_selected"] == 5
    assert report1["total_downloaded_valid"] == 1
    assert report1["total_exact_duplicates_skipped"] == 1
    assert report1["total_invalid_images"] == 1
    assert report1["total_failed"] == 1
    assert report1["total_rejected_policy"] == 1
    assert report1["policy_verification"]["disallowed_licences_downloaded"] == 0
    assert report1["policy_verification"]["preserved_specimens_downloaded"] == 0
    assert report1["policy_verification"]["missing_required_attribution_downloaded"] == 0

    saved_files = list((pm.animals_dir / "birds" / "pavo_cristatus").glob("*"))
    assert len(saved_files) == 1
    assert saved_files[0].name == "c_good.jpg"

    # Re-running resumes and skips already verified file without creating duplicates.
    report2 = dl.run(candidate_csv=cand_csv)
    assert report2["total_downloaded_valid"] == 1
    assert report2["total_skipped_existing_valid"] == 1
    assert report2["total_newly_downloaded"] == 0
    assert len(list((pm.animals_dir / "birds" / "pavo_cristatus").glob("*"))) == 1


def test_targeted_retry_only_retries_transient_errors(tmp_path: Path) -> None:
    pm = PathManager.from_root(tmp_path)
    pm.ensure_core_dirs()

    valid_bytes = _jpeg_bytes(color=(10, 90, 140))
    url_timeout = "https://example.org/timeout.jpg"
    url_404 = "https://example.org/perm404.jpg"
    url_invalid = "https://example.org/invalid.jpg"

    cand_csv = pm.metadata_dir / "phase3_candidate_images.csv"
    cands = [
        _base_cand(candidate_id="c_timeout", image_url=url_timeout),
        _base_cand(candidate_id="c_404", image_url=url_404),
        _base_cand(candidate_id="c_invalid", image_url=url_invalid),
    ]
    with cand_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PHASE3_CANDIDATE_HEADERS)
        w.writeheader()
        w.writerows(cands)

    # Seed manifest with 1 transient ReadTimeout + 2 permanent failures.
    man_csv = pm.metadata_dir / "phase3_download_manifest.csv"
    from src.dataset.phase3_downloader import MANIFEST_HEADERS

    seeded = [
        {**{h: "" for h in MANIFEST_HEADERS}, "candidate_id": "c_timeout", "download_status": "failed", "error_type": "ReadTimeout"},
        {**{h: "" for h in MANIFEST_HEADERS}, "candidate_id": "c_404", "download_status": "failed", "error_type": "http_error", "http_status": "404"},
        {**{h: "" for h in MANIFEST_HEADERS}, "candidate_id": "c_invalid", "download_status": "invalid_image", "error_type": "validation_invalid_format"},
    ]
    with man_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_HEADERS)
        w.writeheader()
        w.writerows(seeded)

    called_urls: list[str] = []

    class _TrackingSession:
        def get(self, url: str, stream=True, timeout=None, allow_redirects=True):
            called_urls.append(url)
            return _FakeResp(content=valid_bytes)

    dl = Phase3Downloader(
        pm,
        max_workers=1,
        per_host_delay_seconds=0.0,
        min_free_disk_gb=0.01,
        session=_TrackingSession(),  # type: ignore[arg-type]
    )
    report = dl.run(
        candidate_csv=cand_csv,
        retry_failed=True,
        retry_error_types=TRANSIENT_ERROR_TYPES,
    )
    # ONLY ReadTimeout URL was contacted; permanent failures untouched!
    assert called_urls == [url_timeout]
    assert report["retry_summary"]["transient_attempted"] == 1
    assert report["retry_summary"]["recovered_valid"] == 1
    assert report["retry_summary"]["permanent_failures_not_retried"] == 2
    assert report["total_downloaded_valid"] == 1
    assert report["total_failed"] == 1
    assert report["total_invalid_images"] == 1
