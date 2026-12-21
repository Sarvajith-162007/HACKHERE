"""Selective, resumable dataset acquisition framework.

SAFETY GUARANTEES:
- ``dry_run=True`` by default — never downloads files unless explicitly enabled.
- Never downloads entire large datasets; processes strictly rows in ``download_manifest.csv``.
- Skips already-downloaded valid images (resumable).
- Validates every acquired image immediately and never silently discards failures.
- Logs all failed or unavailable downloads to ``failed_downloads.csv``.
"""

from __future__ import annotations

import csv
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from src.dataset.dataset_selector import DOWNLOAD_MANIFEST_HEADERS
from src.preprocessing.image_validator import ImageValidator
from src.utils.logging_config import get_logger
from src.utils.path_manager import PathManager

logger = get_logger("dataset.downloader")

IMAGE_RECORDS_HEADERS: list[str] = [
    "image_id",
    "relative_image_path",
    "kingdom",
    "biological_category",
    "common_name",
    "scientific_name",
    "species_id",
    "dataset_source",
    "original_image_id",
    "licence",
    "attribution",
    "width",
    "height",
    "file_size_bytes",
    "sha256",
    "dhash",
    "latitude",
    "longitude",
    "location_id",
    "observation_date",
    "collection_or_recording_id",
    "original_observation_id",
    "validation_status",
    "validation_notes",
    "ingested_at_utc",
]

FAILED_DOWNLOADS_HEADERS: list[str] = [
    "manifest_id",
    "dataset_source",
    "original_image_id",
    "scientific_name",
    "source_url_or_path",
    "target_relative_path",
    "error_type",
    "error_message",
    "http_status",
    "attempts",
    "failed_at_utc",
]


@dataclass
class DownloadSummary:
    """Summary counters for a manifest execution run."""

    dry_run: bool
    total_manifest_rows: int
    planned_or_downloaded: int
    skipped_existing_valid: int
    failed: int
    invalid_after_download: int


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _is_http_url(locator: str) -> bool:
    parsed = urlparse(locator)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


class SelectiveDownloader:
    """Executes selective image acquisition from an approved ``download_manifest.csv``."""

    def __init__(
        self,
        path_manager: PathManager,
        validator: ImageValidator | None = None,
        timeout_seconds: int = 30,
        max_retries: int = 3,
        retry_backoff_seconds: float = 2.0,
        min_delay_seconds: float = 0.25,
        chunk_size_bytes: int = 65536,
        user_agent: str = "HACKHERE-Biodiversity-Research/0.1",
        verify_ssl: bool = True,
    ) -> None:
        self.paths = path_manager
        self.validator = validator or ImageValidator()
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.min_delay_seconds = min_delay_seconds
        self.chunk_size_bytes = chunk_size_bytes
        self.user_agent = user_agent
        self.verify_ssl = verify_ssl

    def _append_csv_row(self, csv_path: Path, headers: list[str], row: dict[str, Any]) -> None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not csv_path.exists() or csv_path.stat().st_size == 0
        with csv_path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=headers)
            if write_header:
                writer.writeheader()
            writer.writerow({h: "" if row.get(h) is None else str(row.get(h, "")) for h in headers})

    def _log_failure(
        self,
        row: dict[str, str],
        error_type: str,
        error_message: str,
        http_status: str = "",
        attempts: int = 1,
        failed_csv: Path | None = None,
    ) -> None:
        target_csv = failed_csv or self.paths.failed_downloads_csv
        self._append_csv_row(
            target_csv,
            FAILED_DOWNLOADS_HEADERS,
            {
                "manifest_id": row.get("manifest_id", ""),
                "dataset_source": row.get("dataset_source", ""),
                "original_image_id": row.get("original_image_id", ""),
                "scientific_name": row.get("scientific_name", ""),
                "source_url_or_path": row.get("source_url_or_path", ""),
                "target_relative_path": row.get("target_relative_path", ""),
                "error_type": error_type,
                "error_message": error_message,
                "http_status": http_status,
                "attempts": attempts,
                "failed_at_utc": _utc_now_iso(),
            },
        )
        logger.warning(
            "Acquisition failed [%s] %s (%s): %s",
            error_type,
            row.get("original_image_id", ""),
            row.get("scientific_name", ""),
            error_message,
        )

    def _download_http(self, url: str, target_path: Path) -> tuple[bool, str, str, str, int]:
        """Download URL to ``target_path`` via a temp `.part` file with retries."""
        target_path.parent.mkdir(parents=True, exist_ok=True)
        part_path = target_path.with_suffix(target_path.suffix + ".part")
        headers = {"User-Agent": self.user_agent}

        last_err_type = "network_error"
        last_err_msg = ""
        last_status = ""

        for attempt in range(1, self.max_retries + 1):
            try:
                with requests.get(
                    url,
                    headers=headers,
                    stream=True,
                    timeout=self.timeout_seconds,
                    verify=self.verify_ssl,
                ) as resp:
                    last_status = str(resp.status_code)
                    if resp.status_code >= 400:
                        last_err_type = "http_error"
                        last_err_msg = f"HTTP {resp.status_code} for {url}"
                        if resp.status_code in {400, 401, 403, 404, 410}:
                            return False, last_err_type, last_err_msg, last_status, attempt
                        raise requests.HTTPError(last_err_msg)

                    with part_path.open("wb") as out:
                        for chunk in resp.iter_content(chunk_size=self.chunk_size_bytes):
                            if chunk:
                                out.write(chunk)

                part_path.replace(target_path)
                return True, "", "", last_status, attempt

            except requests.RequestException as exc:
                last_err_type = type(exc).__name__
                last_err_msg = str(exc)
                if part_path.exists():
                    part_path.unlink(missing_ok=True)
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_seconds * attempt)

        return False, last_err_type, last_err_msg, last_status, self.max_retries

    def _copy_local(self, source_path: Path, target_path: Path) -> tuple[bool, str, str]:
        """Copy a local image file non-destructively (keeps original untouched)."""
        if not source_path.exists():
            return False, "local_file_missing", f"Local source file not found: {source_path}"
        if not source_path.is_file():
            return False, "invalid_local_source", f"Local source is not a file: {source_path}"
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target_path)
        return True, "", ""

    def run_manifest(
        self,
        manifest_path: str | Path | None = None,
        dry_run: bool = True,
        allow_downloads: bool = False,
        skip_existing_valid: bool = True,
        max_items: int | None = None,
        records_csv: Path | None = None,
        failed_csv: Path | None = None,
        allow_local_copy: bool = True,
    ) -> DownloadSummary:
        """Process a ``download_manifest.csv`` incrementally.

        If ``dry_run=True`` OR ``allow_downloads=False``, no network downloads
        are performed; the method validates targets and reports what would happen.
        """
        mpath = Path(manifest_path) if manifest_path else self.paths.download_manifest_csv
        if not mpath.exists():
            raise FileNotFoundError(f"Download manifest not found: {mpath}")

        records_target = records_csv or self.paths.image_records_csv
        failed_target = failed_csv or self.paths.failed_downloads_csv

        with mpath.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))

        if max_items is not None:
            rows = rows[:max_items]

        planned_or_downloaded = 0
        skipped_existing = 0
        failed = 0
        invalid_after = 0
        updated_rows: list[dict[str, str]] = []

        for row in rows:
            rel_target = row.get("target_relative_path", "").strip()
            locator = row.get("source_url_or_path", "").strip()

            if not rel_target:
                failed += 1
                if not dry_run:
                    self._log_failure(row, "missing_target_path", "target_relative_path is empty", failed_csv=failed_target)
                    row["status"] = "failed"
                updated_rows.append(row)
                continue

            try:
                target_path = self.paths.ensure_within_root(self.paths.root / rel_target)
            except ValueError as exc:
                failed += 1
                if not dry_run:
                    self._log_failure(row, "invalid_target_path", str(exc), failed_csv=failed_target)
                    row["status"] = "failed"
                updated_rows.append(row)
                continue

            if skip_existing_valid and target_path.exists():
                val = self.validator.validate_file(target_path)
                if val.is_valid:
                    skipped_existing += 1
                    row["status"] = "skipped_existing_valid"
                    updated_rows.append(row)
                    continue

            if not locator:
                failed += 1
                if not dry_run:
                    self._log_failure(row, "missing_source_locator", "source_url_or_path is empty", failed_csv=failed_target)
                    row["status"] = "failed"
                updated_rows.append(row)
                continue

            is_http = _is_http_url(locator)
            if dry_run or (is_http and not allow_downloads):
                planned_or_downloaded += 1
                logger.info(
                    "[DRY-RUN] Would acquire %s -> %s (%s)",
                    locator,
                    rel_target,
                    row.get("scientific_name", ""),
                )
                updated_rows.append(row)
                continue

            if is_http:
                ok, err_type, err_msg, status_code, attempts = self._download_http(locator, target_path)
                if self.min_delay_seconds > 0:
                    time.sleep(self.min_delay_seconds)
            else:
                if not allow_local_copy:
                    ok, err_type, err_msg, status_code, attempts = (
                        False,
                        "local_copy_disabled",
                        f"Local copy disabled for {locator}",
                        "",
                        1,
                    )
                else:
                    ok, err_type, err_msg = self._copy_local(Path(locator), target_path)
                    status_code, attempts = "", 1

            if not ok:
                failed += 1
                self._log_failure(
                    row,
                    err_type,
                    err_msg,
                    http_status=status_code,
                    attempts=attempts,
                    failed_csv=failed_target,
                )
                row["status"] = "failed"
                updated_rows.append(row)
                continue

            # Validate immediately without silently discarding invalid files.
            val = self.validator.validate_file(target_path)
            status = val.status
            if not val.is_valid:
                invalid_after += 1
                self._log_failure(
                    row,
                    "validation_failed",
                    val.notes,
                    attempts=attempts,
                    failed_csv=failed_target,
                )
                row["status"] = f"acquired_{status}"
            else:
                planned_or_downloaded += 1
                row["status"] = "downloaded_valid"

            self._append_csv_row(
                records_target,
                IMAGE_RECORDS_HEADERS,
                {
                    "image_id": row.get("image_id", ""),
                    "relative_image_path": rel_target,
                    "kingdom": row.get("kingdom", ""),
                    "biological_category": row.get("biological_category", ""),
                    "common_name": row.get("common_name", ""),
                    "scientific_name": row.get("scientific_name", ""),
                    "species_id": row.get("species_id", ""),
                    "dataset_source": row.get("dataset_source", ""),
                    "original_image_id": row.get("original_image_id", ""),
                    "licence": row.get("licence", ""),
                    "attribution": row.get("attribution", ""),
                    "width": val.width or row.get("width", ""),
                    "height": val.height or row.get("height", ""),
                    "file_size_bytes": val.file_size_bytes,
                    "sha256": val.sha256,
                    "dhash": val.dhash,
                    "latitude": row.get("latitude", ""),
                    "longitude": row.get("longitude", ""),
                    "location_id": row.get("location_id", ""),
                    "observation_date": row.get("observation_date", ""),
                    "collection_or_recording_id": row.get("collection_or_recording_id", ""),
                    "original_observation_id": row.get("original_observation_id", ""),
                    "validation_status": status,
                    "validation_notes": val.notes,
                    "ingested_at_utc": _utc_now_iso(),
                },
            )
            updated_rows.append(row)

        if not dry_run and max_items is None:
            with mpath.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=DOWNLOAD_MANIFEST_HEADERS)
                writer.writeheader()
                for r in updated_rows:
                    writer.writerow({h: r.get(h, "") for h in DOWNLOAD_MANIFEST_HEADERS})

        return DownloadSummary(
            dry_run=dry_run or not allow_downloads,
            total_manifest_rows=len(rows),
            planned_or_downloaded=planned_or_downloaded,
            skipped_existing_valid=skipped_existing,
            failed=failed,
            invalid_after_download=invalid_after,
        )
