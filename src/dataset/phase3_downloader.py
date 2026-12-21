"""Phase 3 – Step 2: Resumable, licence-enforced acquisition of the 4,268 approved images.

Builds directly on existing Phase 1-3 components:
- PathManager, taxonomy_mapper, logging_config
- ImageValidator (open/decode/format/dimensions/SHA-256/dHash)
- duplicate_detector (exact SHA-256 & per-species perceptual dHash)
- acquisition_preview (strict licence & URL validation rules)

Safety guarantees:
- Only downloads rows from phase3_candidate_images.csv with selected_for_preview == "yes".
- Strictly enforces CC0, CC-BY, CC-BY-SA only.
- Refuses PRESERVED_SPECIMEN, missing required attribution, invalid URLs, and square thumbnails.
- Streams downloads to a temp .part file, validates BEFORE moving into final species folder.
- Resumable: skips already-verified valid files on re-run without creating duplicates.
- Preserves original downloaded images without destructive resizing.
"""

from __future__ import annotations

import csv
import json
import shutil
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from src.dataset.acquisition_preview import (
    APPROVED_LICENCES,
    is_valid_image_url,
    normalize_licence,
)
from src.dataset.dataset_downloader import IMAGE_RECORDS_HEADERS
from src.dataset.taxonomy_mapper import validate_taxonomy
from src.preprocessing.duplicate_detector import find_near_duplicates
from src.preprocessing.image_validator import ImageValidator
from src.utils.logging_config import get_logger
from src.utils.path_manager import PathManager

logger = get_logger("dataset.phase3_downloader")

TRANSIENT_ERROR_TYPES: frozenset[str] = frozenset({"ReadTimeout", "ConnectionError"})

USER_AGENT = (
    "HACKHERE-BeyondTheCanopy/0.3 (OOTY HACKS 2026 biodiversity dataset acquisition; "
    "CC0/CC-BY/CC-BY-SA only, rate-limited)"
)

MANIFEST_HEADERS: list[str] = [
    "candidate_id",
    "species_id",
    "kingdom",
    "biological_category",
    "scientific_name",
    "common_name",
    "dataset_source",
    "occurrence_or_observation_id",
    "original_observation_url",
    "basis_of_record",
    "image_url",
    "resolved_image_size",
    "licence_normalized",
    "licence_raw",
    "author",
    "attribution",
    "attribution_source",
    "attribution_status",
    "geographical_coverage",
    "latitude",
    "longitude",
    "observation_date",
    "download_status",  # "downloaded_valid" | "skipped_existing_valid" | "skipped_duplicate" | "failed" | "invalid_image" | "rejected_policy" | "pending"
    "local_relative_path",
    "image_format",
    "width",
    "height",
    "file_size_bytes",
    "sha256",
    "dhash",
    "validation_status",
    "validation_notes",
    "duplicate_status",  # "unique" | "exact_sha256_duplicate" | "near_duplicate_dhash"
    "duplicate_of",
    "http_status",
    "attempts",
    "error_type",
    "error_message",
    "updated_at_utc",
]

FAILED_HEADERS: list[str] = [
    "candidate_id",
    "species_id",
    "scientific_name",
    "dataset_source",
    "occurrence_or_observation_id",
    "image_url",
    "download_status",
    "validation_status",
    "http_status",
    "attempts",
    "error_type",
    "error_message",
    "failed_at_utc",
]

_FORMAT_TO_EXT: dict[str, str] = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
    "BMP": ".bmp",
    "TIFF": ".tif",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def check_candidate_policy(row: dict[str, str]) -> tuple[bool, str]:
    """Verify a candidate row strictly passes every approved Phase 3 policy gate."""
    if (row.get("selected_for_preview") or "").strip().lower() != "yes":
        return False, "not_selected_for_preview"

    raw_lic = row.get("licence_raw") or row.get("licence_normalized") or ""
    norm_lic, lic_status = normalize_licence(raw_lic)
    if lic_status != "approved" or norm_lic not in APPROVED_LICENCES:
        return False, f"disallowed_licence:{norm_lic}"

    if "PRESERVED_SPECIMEN" in (row.get("basis_of_record") or "").upper():
        return False, "preserved_specimen_forbidden"

    attrib = (row.get("attribution") or "").strip()
    if norm_lic in {"CC-BY", "CC-BY-SA"} and not attrib:
        return False, "missing_required_attribution"
    if (row.get("attribution_status") or "").strip() == "missing_required":
        return False, "missing_required_attribution"

    url = (row.get("image_url") or "").strip()
    ok_url, url_reason = is_valid_image_url(url)
    if not ok_url:
        return False, url_reason
    if "/square." in url.lower():
        return False, "square_thumbnail_forbidden"

    tax = validate_taxonomy(
        row.get("scientific_name", ""),
        row.get("kingdom", ""),
        row.get("biological_category", ""),
    )
    if not tax.is_valid:
        return False, f"invalid_taxonomy:{tax.reason}"

    return True, "ok"


class _HostRateLimiter:
    """Thread-safe polite per-host request spacing."""

    def __init__(self, min_delay_seconds: float = 0.15) -> None:
        self.min_delay = min_delay_seconds
        self._lock = threading.Lock()
        self._last_by_host: dict[str, float] = {}

    def wait(self, url: str) -> None:
        host = urlparse(url).netloc.lower()
        while True:
            with self._lock:
                now = time.monotonic()
                prev = self._last_by_host.get(host, 0.0)
                wait_for = self.min_delay - (now - prev)
                if wait_for <= 0:
                    self._last_by_host[host] = now
                    return
            time.sleep(min(wait_for, 0.5))


class Phase3Downloader:
    """Resumable, policy-enforced streaming image downloader for Phase 3 – Step 2."""

    def __init__(
        self,
        path_manager: PathManager,
        validator: ImageValidator | None = None,
        max_workers: int = 4,
        connect_timeout: float = 10.0,
        read_timeout: float = 30.0,
        max_retries: int = 3,
        retry_backoff_seconds: float = 1.5,
        per_host_delay_seconds: float = 0.12,
        chunk_size_bytes: int = 65536,
        max_file_size_mb: float = 25.0,
        min_free_disk_gb: float = 5.0,
        session: requests.Session | None = None,
    ) -> None:
        self.paths = path_manager
        self.validator = validator or ImageValidator(min_width=64, min_height=64, max_file_size_mb=max_file_size_mb)
        self.max_workers = max_workers
        self.timeout = (connect_timeout, read_timeout)
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff_seconds
        self.rate_limiter = _HostRateLimiter(per_host_delay_seconds)
        self.chunk_size = chunk_size_bytes
        self.max_file_bytes = int(max_file_size_mb * 1024 * 1024)
        self.min_free_disk_gb = min_free_disk_gb
        self.tmp_dir = self.paths.datasets_dir / "tmp_downloads"
        self._custom_session = session
        self._local = threading.local()
        self._hash_lock = threading.Lock()
        self._sha256_owner: dict[str, str] = {}

    def _get_session(self) -> requests.Session:
        if self._custom_session is not None:
            return self._custom_session
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update({"User-Agent": USER_AGENT})
            self._local.session = sess
        return sess

    def _base_manifest_row(self, cand: dict[str, str]) -> dict[str, str]:
        return {
            "candidate_id": cand.get("candidate_id", ""),
            "species_id": cand.get("species_id", ""),
            "kingdom": cand.get("kingdom", ""),
            "biological_category": cand.get("biological_category", ""),
            "scientific_name": cand.get("scientific_name", ""),
            "common_name": cand.get("common_name", ""),
            "dataset_source": cand.get("dataset_source", ""),
            "occurrence_or_observation_id": cand.get("occurrence_or_observation_id", ""),
            "original_observation_url": cand.get("original_observation_url", ""),
            "basis_of_record": cand.get("basis_of_record", ""),
            "image_url": cand.get("image_url", ""),
            "resolved_image_size": cand.get("resolved_image_size", ""),
            "licence_normalized": cand.get("licence_normalized", ""),
            "licence_raw": cand.get("licence_raw", ""),
            "author": cand.get("author", ""),
            "attribution": cand.get("attribution", ""),
            "attribution_source": cand.get("attribution_source", ""),
            "attribution_status": cand.get("attribution_status", ""),
            "geographical_coverage": cand.get("geographical_coverage", ""),
            "latitude": cand.get("latitude", ""),
            "longitude": cand.get("longitude", ""),
            "observation_date": cand.get("observation_date", ""),
            "download_status": "pending",
            "local_relative_path": "",
            "image_format": "",
            "width": "",
            "height": "",
            "file_size_bytes": "",
            "sha256": "",
            "dhash": "",
            "validation_status": "",
            "validation_notes": "",
            "duplicate_status": "unique",
            "duplicate_of": "",
            "http_status": "",
            "attempts": "0",
            "error_type": "",
            "error_message": "",
            "updated_at_utc": _utc_now_iso(),
        }

    def _download_stream_to_temp(self, url: str, part_path: Path) -> tuple[bool, str, int, str, str]:
        """Stream URL into ``part_path`` with retries/backoff and size cap."""
        part_path.parent.mkdir(parents=True, exist_ok=True)
        session = self._get_session()
        last_status = ""
        last_err_type = "network_error"
        last_err_msg = ""

        for attempt in range(1, self.max_retries + 1):
            try:
                self.rate_limiter.wait(url)
                with session.get(url, stream=True, timeout=self.timeout, allow_redirects=True) as resp:
                    last_status = str(resp.status_code)
                    if resp.status_code >= 400:
                        last_err_type = "http_error"
                        last_err_msg = f"HTTP {resp.status_code}"
                        # Permanent client errors: do not retry.
                        if resp.status_code in {400, 401, 403, 404, 410}:
                            return False, last_status, attempt, last_err_type, last_err_msg
                        if resp.status_code == 429 and attempt < self.max_retries:
                            time.sleep(self.retry_backoff * (2 ** attempt))
                            continue
                        if attempt < self.max_retries:
                            time.sleep(self.retry_backoff * attempt)
                            continue
                        return False, last_status, attempt, last_err_type, last_err_msg

                    ctype = (resp.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                    if ctype and not (ctype.startswith("image/") or ctype == "application/octet-stream"):
                        return False, last_status, attempt, "non_image_content_type", f"Content-Type={ctype}"

                    written = 0
                    with part_path.open("wb") as out:
                        for chunk in resp.iter_content(chunk_size=self.chunk_size):
                            if not chunk:
                                continue
                            written += len(chunk)
                            if written > self.max_file_bytes:
                                out.close()
                                part_path.unlink(missing_ok=True)
                                return False, last_status, attempt, "too_large", f"Exceeded {self.max_file_bytes} bytes"
                            out.write(chunk)

                    if written == 0:
                        part_path.unlink(missing_ok=True)
                        return False, last_status, attempt, "empty_response", "Server returned 0 bytes"
                    return True, last_status, attempt, "", ""

            except requests.RequestException as exc:
                part_path.unlink(missing_ok=True)
                last_err_type = type(exc).__name__
                last_err_msg = str(exc)[:300]
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff * attempt)

        return False, last_status, self.max_retries, last_err_type, last_err_msg

    def _process_one(self, cand: dict[str, str]) -> dict[str, str]:
        row = self._base_manifest_row(cand)
        cid = row["candidate_id"]

        ok_policy, reason = check_candidate_policy(cand)
        if not ok_policy:
            row["download_status"] = "rejected_policy"
            row["error_type"] = "policy_violation"
            row["error_message"] = reason
            row["updated_at_utc"] = _utc_now_iso()
            return row

        # Safe unique temp file per candidate inside datasets/tmp_downloads.
        safe_cid = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in cid)
        # Note: Pillow needs an image extension or allowed suffix check; download to .part first,
        # rename temporarily to .bin? Better: append guessed extension for ImageValidator suffix check.
        url_path_ext = Path(urlparse(row["image_url"]).path).suffix.lower()
        tmp_ext = url_path_ext if url_path_ext in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"} else ".jpg"
        part_path = self.tmp_dir / f"{safe_cid}.part{tmp_ext}"

        ok_dl, http_status, attempts, err_type, err_msg = self._download_stream_to_temp(row["image_url"], part_path)
        row["http_status"] = http_status
        row["attempts"] = str(attempts)
        if not ok_dl:
            part_path.unlink(missing_ok=True)
            row["download_status"] = "failed"
            row["error_type"] = err_type
            row["error_message"] = err_msg
            row["updated_at_utc"] = _utc_now_iso()
            return row

        # Validate BEFORE moving into any primary species folder!
        val = self.validator.validate_file(part_path)
        row["validation_status"] = val.status
        row["validation_notes"] = val.notes
        row["image_format"] = val.image_format
        row["width"] = "" if val.width is None else str(val.width)
        row["height"] = "" if val.height is None else str(val.height)
        row["file_size_bytes"] = str(val.file_size_bytes)
        row["sha256"] = val.sha256
        row["dhash"] = val.dhash

        if not val.is_valid:
            part_path.unlink(missing_ok=True)
            row["download_status"] = "invalid_image"
            row["error_type"] = f"validation_{val.status}"
            row["error_message"] = val.notes
            row["updated_at_utc"] = _utc_now_iso()
            return row

        # Exact SHA-256 deduplication across the entire collection.
        with self._hash_lock:
            existing_owner = self._sha256_owner.get(val.sha256)
            if existing_owner and existing_owner != cid:
                part_path.unlink(missing_ok=True)
                row["download_status"] = "skipped_duplicate"
                row["duplicate_status"] = "exact_sha256_duplicate"
                row["duplicate_of"] = existing_owner
                row["updated_at_utc"] = _utc_now_iso()
                return row
            self._sha256_owner[val.sha256] = cid

        final_ext = _FORMAT_TO_EXT.get(val.image_format.upper(), ".jpg")
        sp_dir = self.paths.species_dir(row["kingdom"], row["biological_category"], row["species_id"])
        sp_dir.mkdir(parents=True, exist_ok=True)
        final_path = self.paths.ensure_within_root(sp_dir / f"{safe_cid}{final_ext}")

        # Atomic move into final species folder (Windows-safe replace across same drive).
        shutil.move(str(part_path), str(final_path))
        row["local_relative_path"] = self.paths.relative_posix(final_path)
        row["download_status"] = "downloaded_valid"
        row["duplicate_status"] = "unique"
        row["updated_at_utc"] = _utc_now_iso()
        return row

    def _write_manifest(self, manifest_path: Path, rows: list[dict[str, str]]) -> None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = manifest_path.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=MANIFEST_HEADERS)
            writer.writeheader()
            for r in rows:
                writer.writerow({h: r.get(h, "") for h in MANIFEST_HEADERS})
        tmp.replace(manifest_path)

    def _write_failed(self, failed_path: Path, rows: list[dict[str, str]]) -> None:
        failed_path.parent.mkdir(parents=True, exist_ok=True)
        bad_statuses = {"failed", "invalid_image", "rejected_policy"}
        tmp = failed_path.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=FAILED_HEADERS)
            writer.writeheader()
            for r in rows:
                if r.get("download_status") in bad_statuses:
                    writer.writerow(
                        {
                            "candidate_id": r.get("candidate_id", ""),
                            "species_id": r.get("species_id", ""),
                            "scientific_name": r.get("scientific_name", ""),
                            "dataset_source": r.get("dataset_source", ""),
                            "occurrence_or_observation_id": r.get("occurrence_or_observation_id", ""),
                            "image_url": r.get("image_url", ""),
                            "download_status": r.get("download_status", ""),
                            "validation_status": r.get("validation_status", ""),
                            "http_status": r.get("http_status", ""),
                            "attempts": r.get("attempts", ""),
                            "error_type": r.get("error_type", ""),
                            "error_message": r.get("error_message", ""),
                            "failed_at_utc": r.get("updated_at_utc", ""),
                        }
                    )
        tmp.replace(failed_path)

    def _sync_image_records_csv(self, rows: list[dict[str, str]]) -> None:
        valid_rows = [r for r in rows if r.get("download_status") in {"downloaded_valid", "skipped_existing_valid"}]
        tmp = self.paths.image_records_csv.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=IMAGE_RECORDS_HEADERS)
            writer.writeheader()
            for r in valid_rows:
                writer.writerow(
                    {
                        "image_id": r.get("candidate_id", ""),
                        "relative_image_path": r.get("local_relative_path", ""),
                        "kingdom": r.get("kingdom", ""),
                        "biological_category": r.get("biological_category", ""),
                        "common_name": r.get("common_name", ""),
                        "scientific_name": r.get("scientific_name", ""),
                        "species_id": r.get("species_id", ""),
                        "dataset_source": r.get("dataset_source", ""),
                        "original_image_id": r.get("occurrence_or_observation_id", ""),
                        "licence": r.get("licence_normalized", ""),
                        "attribution": r.get("attribution", ""),
                        "width": r.get("width", ""),
                        "height": r.get("height", ""),
                        "file_size_bytes": r.get("file_size_bytes", ""),
                        "sha256": r.get("sha256", ""),
                        "dhash": r.get("dhash", ""),
                        "latitude": r.get("latitude", ""),
                        "longitude": r.get("longitude", ""),
                        "location_id": "",
                        "observation_date": r.get("observation_date", ""),
                        "collection_or_recording_id": r.get("occurrence_or_observation_id", ""),
                        "original_observation_id": r.get("occurrence_or_observation_id", ""),
                        "validation_status": r.get("validation_status", ""),
                        "validation_notes": r.get("validation_notes", ""),
                        "ingested_at_utc": r.get("updated_at_utc", ""),
                    }
                )
        tmp.replace(self.paths.image_records_csv)

    def _flag_near_duplicates(self, rows: list[dict[str, str]], hamming_threshold: int = 4) -> int:
        """Non-destructively flag perceptual near-duplicates within each species."""
        by_sp: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in rows:
            if r.get("download_status") in {"downloaded_valid", "skipped_existing_valid"} and r.get("dhash"):
                by_sp[r["species_id"]].append(
                    {
                        "image_id": r["candidate_id"],
                        "relative_image_path": r["local_relative_path"],
                        "species_id": r["species_id"],
                        "sha256": r["sha256"],
                        "dhash": r["dhash"],
                    }
                )
        flagged_map: dict[str, str] = {}
        for sp_id, items in by_sp.items():
            pairs = find_near_duplicates(items, hamming_threshold=hamming_threshold, same_species_only=True)
            for p in pairs:
                # Flag the second image (non-destructive: keeps file on disk!).
                if p.image_id_b not in flagged_map:
                    flagged_map[p.image_id_b] = p.image_id_a

        for r in rows:
            cid = r.get("candidate_id", "")
            if cid in flagged_map and r.get("duplicate_status") == "unique":
                r["duplicate_status"] = "near_duplicate_dhash"
                r["duplicate_of"] = flagged_map[cid]
        return len(flagged_map)

    def run(
        self,
        candidate_csv: Path | None = None,
        manifest_csv: Path | None = None,
        failed_csv: Path | None = None,
        report_json: Path | None = None,
        report_md: Path | None = None,
        retry_failed: bool = False,
        retry_error_types: set[str] | frozenset[str] | None = None,
        max_items: int | None = None,
        checkpoint_every: int = 100,
    ) -> dict[str, Any]:
        """Execute resumable selective acquisition for all approved candidates."""
        cand_path = candidate_csv or (self.paths.metadata_dir / "phase3_candidate_images.csv")
        man_path = manifest_csv or (self.paths.metadata_dir / "phase3_download_manifest.csv")
        fail_path = failed_csv or (self.paths.reports_dir / "phase3_failed_downloads.csv")
        json_path = report_json or (self.paths.reports_dir / "phase3_download_report.json")
        md_path = report_md or (self.paths.reports_dir / "phase3_download_report.md")

        # Disk headroom safety check.
        free_gb = shutil.disk_usage(self.paths.root).free / (1024**3)
        if free_gb < self.min_free_disk_gb:
            raise RuntimeError(
                f"Insufficient disk space: {free_gb:.2f} GB free (< {self.min_free_disk_gb:.2f} GB minimum)."
            )

        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        with cand_path.open("r", encoding="utf-8", newline="") as fh:
            selected_cands = [
                r for r in csv.DictReader(fh)
                if (r.get("selected_for_preview") or "").strip().lower() == "yes"
            ]
        if max_items is not None:
            selected_cands = selected_cands[:max_items]

        # Load existing manifest for resumability.
        existing_by_id: dict[str, dict[str, str]] = {}
        if man_path.exists():
            with man_path.open("r", encoding="utf-8", newline="") as mfh:
                for r in csv.DictReader(mfh):
                    cid = r.get("candidate_id", "")
                    if cid:
                        existing_by_id[cid] = r

        results_by_id: dict[str, dict[str, str]] = {}
        to_download: list[dict[str, str]] = []
        self._sha256_owner.clear()

        for cand in selected_cands:
            cid = cand["candidate_id"]
            prev = existing_by_id.get(cid)
            if prev:
                prev_status = prev.get("download_status", "")
                rel = prev.get("local_relative_path", "")
                if prev_status in {"downloaded_valid", "skipped_existing_valid"} and rel:
                    disk_path = self.paths.root / rel
                    if disk_path.exists():
                        val = self.validator.validate_file(disk_path)
                        if val.is_valid:
                            prev["download_status"] = "skipped_existing_valid"
                            prev["validation_status"] = "valid"
                            prev["sha256"] = val.sha256
                            prev["dhash"] = val.dhash
                            prev["file_size_bytes"] = str(val.file_size_bytes)
                            prev["width"] = str(val.width)
                            prev["height"] = str(val.height)
                            self._sha256_owner[val.sha256] = cid
                            results_by_id[cid] = prev
                            continue
                elif prev_status == "skipped_duplicate":
                    results_by_id[cid] = prev
                    continue
                elif prev_status in {"failed", "invalid_image", "rejected_policy"}:
                    if not retry_failed:
                        results_by_id[cid] = prev
                        continue
                    if retry_error_types is not None:
                        if prev_status != "failed" or prev.get("error_type", "") not in retry_error_types:
                            results_by_id[cid] = prev
                            continue
            to_download.append(cand)

        retry_candidate_ids = {
            c["candidate_id"]
            for c in to_download
            if c["candidate_id"] in existing_by_id
            and existing_by_id[c["candidate_id"]].get("download_status") == "failed"
        }

        logger.info(
            "Phase 3 downloader starting: total_selected=%d, already_verified=%d, to_download=%d, free_disk_gb=%.2f",
            len(selected_cands),
            len(results_by_id),
            len(to_download),
            free_gb,
        )

        # Download concurrently with conservative workers and periodic checkpoints.
        processed = 0
        if to_download:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                future_map = {pool.submit(self._process_one, c): c["candidate_id"] for c in to_download}
                for fut in as_completed(future_map):
                    cid = future_map[fut]
                    row = fut.result()
                    results_by_id[cid] = row
                    processed += 1
                    if processed % checkpoint_every == 0:
                        ordered_ckpt = [
                            results_by_id.get(c["candidate_id"], self._base_manifest_row(c))
                            for c in selected_cands
                        ]
                        self._write_manifest(man_path, ordered_ckpt)
                        self._write_failed(fail_path, ordered_ckpt)
                        ok_so_far = sum(
                            1 for r in ordered_ckpt
                            if r["download_status"] in {"downloaded_valid", "skipped_existing_valid"}
                        )
                        fail_so_far = sum(1 for r in ordered_ckpt if r["download_status"] in {"failed", "invalid_image"})
                        logger.info(
                            "Checkpoint %d/%d new | total_valid=%d | total_failed_or_invalid=%d",
                            processed,
                            len(to_download),
                            ok_so_far,
                            fail_so_far,
                        )

        # Clean up empty temp directory if no `.part` files remain.
        if self.tmp_dir.exists() and not any(self.tmp_dir.iterdir()):
            self.tmp_dir.rmdir()

        ordered_rows = [
            results_by_id.get(c["candidate_id"], self._base_manifest_row(c))
            for c in selected_cands
        ]
        near_dup_count = self._flag_near_duplicates(ordered_rows)

        self._write_manifest(man_path, ordered_rows)
        self._write_failed(fail_path, ordered_rows)
        self._sync_image_records_csv(ordered_rows)

        report = self._build_and_write_report(
            ordered_rows,
            near_dup_count,
            json_path,
            md_path,
            free_gb,
            retry_candidate_ids=retry_candidate_ids,
            retry_error_types=retry_error_types,
        )
        return report

    def _build_and_write_report(
        self,
        rows: list[dict[str, str]],
        near_dup_count: int,
        json_path: Path,
        md_path: Path,
        free_gb_at_start: float,
        retry_candidate_ids: set[str] | None = None,
        retry_error_types: set[str] | frozenset[str] | None = None,
    ) -> dict[str, Any]:
        status_counts = Counter(r["download_status"] for r in rows)
        valid_rows = [r for r in rows if r["download_status"] in {"downloaded_valid", "skipped_existing_valid"}]
        failed_rows = [r for r in rows if r["download_status"] == "failed"]
        invalid_rows = [r for r in rows if r["download_status"] == "invalid_image"]
        policy_rows = [r for r in rows if r["download_status"] == "rejected_policy"]
        pending_rows = [r for r in rows if r["download_status"] == "pending"]
        exact_dup_rows = [r for r in rows if r["duplicate_status"] == "exact_sha256_duplicate"]

        total_bytes = sum(int(r["file_size_bytes"]) for r in valid_rows if r.get("file_size_bytes", "").isdigit())
        by_species: dict[str, dict[str, Any]] = {}
        for r in rows:
            sp_key = r["scientific_name"]
            entry = by_species.setdefault(
                sp_key,
                {
                    "kingdom": r["kingdom"],
                    "category": r["biological_category"],
                    "species_id": r["species_id"],
                    "common_name": r["common_name"],
                    "selected": 0,
                    "downloaded_valid": 0,
                    "failed": 0,
                    "invalid": 0,
                    "exact_duplicates": 0,
                    "near_duplicates": 0,
                    "bytes": 0,
                },
            )
            entry["selected"] += 1
            st = r["download_status"]
            if st in {"downloaded_valid", "skipped_existing_valid"}:
                entry["downloaded_valid"] += 1
                if r.get("file_size_bytes", "").isdigit():
                    entry["bytes"] += int(r["file_size_bytes"])
            elif st == "failed":
                entry["failed"] += 1
            elif st == "invalid_image":
                entry["invalid"] += 1
            if r["duplicate_status"] == "exact_sha256_duplicate":
                entry["exact_duplicates"] += 1
            elif r["duplicate_status"] == "near_duplicate_dhash":
                entry["near_duplicates"] += 1

        by_source_valid = Counter(r["dataset_source"] for r in valid_rows)
        by_licence_valid = Counter(r["licence_normalized"] for r in valid_rows)
        by_attr_valid = Counter(r["attribution_status"] for r in valid_rows)
        by_error = Counter(r["error_type"] for r in (failed_rows + invalid_rows + policy_rows) if r.get("error_type"))

        retry_ids = retry_candidate_ids or set()
        retry_summary: dict[str, Any] | None = None
        if retry_ids:
            recovered = sum(
                1 for r in rows
                if r["candidate_id"] in retry_ids and r["download_status"] == "downloaded_valid"
            )
            dup_on_retry = sum(
                1 for r in rows
                if r["candidate_id"] in retry_ids and r["download_status"] == "skipped_duplicate"
            )
            invalid_on_retry = sum(
                1 for r in rows
                if r["candidate_id"] in retry_ids and r["download_status"] == "invalid_image"
            )
            still_failed = sum(
                1 for r in rows
                if r["candidate_id"] in retry_ids and r["download_status"] == "failed"
            )
            retry_summary = {
                "retry_error_types_allowed": sorted(retry_error_types) if retry_error_types is not None else "all",
                "transient_attempted": len(retry_ids),
                "recovered_valid": recovered,
                "skipped_duplicate_on_retry": dup_on_retry,
                "invalid_on_retry": invalid_on_retry,
                "still_failing": still_failed,
                "permanent_failures_not_retried": len(
                    [r for r in rows if r["candidate_id"] not in retry_ids and r["download_status"] in {"failed", "invalid_image", "rejected_policy"}]
                ),
            }

        payload: dict[str, Any] = {
            "schema_version": "3.2",
            "phase": "3_step_2_acquisition",
            "generated_at_utc": _utc_now_iso(),
            "free_disk_gb_at_start": round(free_gb_at_start, 2),
            "retry_summary": retry_summary,
            "total_selected": len(rows),
            "total_downloaded_valid": len(valid_rows),
            "total_newly_downloaded": status_counts["downloaded_valid"],
            "total_skipped_existing_valid": status_counts["skipped_existing_valid"],
            "total_failed": len(failed_rows),
            "total_invalid_images": len(invalid_rows),
            "total_rejected_policy": len(policy_rows),
            "total_pending": len(pending_rows),
            "total_exact_duplicates_skipped": len(exact_dup_rows),
            "total_near_duplicates_flagged": near_dup_count,
            "actual_storage_bytes": total_bytes,
            "actual_storage_mb": round(total_bytes / (1024 * 1024), 2),
            "actual_storage_gb": round(total_bytes / (1024**3), 3),
            "source_distribution_valid": dict(by_source_valid),
            "licence_distribution_valid": dict(by_licence_valid),
            "attribution_status_valid": dict(by_attr_valid),
            "error_breakdown": dict(by_error.most_common()),
            "policy_verification": {
                "disallowed_licences_downloaded": sum(1 for r in valid_rows if r["licence_normalized"] not in APPROVED_LICENCES),
                "preserved_specimens_downloaded": sum(1 for r in valid_rows if "PRESERVED_SPECIMEN" in r["basis_of_record"].upper()),
                "missing_required_attribution_downloaded": sum(
                    1 for r in valid_rows
                    if r["licence_normalized"] in {"CC-BY", "CC-BY-SA"} and not (r.get("attribution") or "").strip()
                ),
            },
            "per_species": dict(sorted(by_species.items(), key=lambda kv: (kv[1]["kingdom"], kv[1]["category"], kv[0]))),
        }

        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        lines = [
            "# Phase 3 – Step 2: Biodiversity Image Acquisition Report",
            "",
            f"Generated: `{payload['generated_at_utc']}`",
            "",
            "## Summary",
            "",
            f"- **Total selected (approved preview):** {payload['total_selected']:,}",
            f"- **Successfully downloaded & validated:** **{payload['total_downloaded_valid']:,}** "
            f"(newly downloaded: {payload['total_newly_downloaded']:,}, resumed/existing valid: {payload['total_skipped_existing_valid']:,})",
            f"- **Failed downloads:** {payload['total_failed']:,}",
            f"- **Invalid images rejected (corrupt/small/non-image):** {payload['total_invalid_images']:,}",
            f"- **Rejected by policy gate:** {payload['total_rejected_policy']:,}",
            f"- **Pending:** {payload['total_pending']:,}",
            f"- **Exact SHA-256 duplicates skipped:** {payload['total_exact_duplicates_skipped']:,}",
            f"- **Near-duplicates flagged (dHash ≤ 4, preserved on disk):** {payload['total_near_duplicates_flagged']:,}",
            f"- **Actual storage consumed:** **{payload['actual_storage_mb']:,.2f} MB ({payload['actual_storage_gb']:.3f} GB)**",
            "",
            "## Policy & Licence Verification (Downloaded Valid Set)",
            "",
            f"- **Source distribution:** `{dict(by_source_valid)}`",
            f"- **Licence distribution:** `{dict(by_licence_valid)}`",
            f"- **Attribution status:** `{dict(by_attr_valid)}`",
            f"- **Disallowed licences downloaded:** **{payload['policy_verification']['disallowed_licences_downloaded']}** (target: 0)",
            f"- **`PRESERVED_SPECIMEN` downloaded:** **{payload['policy_verification']['preserved_specimens_downloaded']}** (target: 0)",
            f"- **`CC-BY`/`CC-BY-SA` missing attribution downloaded:** **{payload['policy_verification']['missing_required_attribution_downloaded']}** (target: 0)",
            "",
            "## Per-Species Download Counts",
            "",
            "| Kingdom | Category | Scientific Name | Common Name | Selected | Valid | Failed | Invalid | Exact Dup | Near Dup | Size (MB) |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for sci, info in payload["per_species"].items():
            lines.append(
                f"| {info['kingdom']} | {info['category']} | *{sci}* | {info['common_name']} | "
                f"{info['selected']} | **{info['downloaded_valid']}** | {info['failed']} | "
                f"{info['invalid']} | {info['exact_duplicates']} | {info['near_duplicates']} | "
                f"{info['bytes'] / (1024 * 1024):.1f} |"
            )

        if retry_summary:
            lines.extend(
                [
                    "",
                    "## Targeted Transient Retry Summary",
                    "",
                    f"- **Allowed retry error types:** `{retry_summary['retry_error_types_allowed']}`",
                    f"- **Transient records attempted:** {retry_summary['transient_attempted']}",
                    f"- **Recovered valid images:** **{retry_summary['recovered_valid']}**",
                    f"- **Skipped duplicate on retry:** {retry_summary['skipped_duplicate_on_retry']}",
                    f"- **Invalid on retry:** {retry_summary['invalid_on_retry']}",
                    f"- **Still failing:** {retry_summary['still_failing']}",
                    f"- **Permanent/excluded failures NOT retried:** {retry_summary['permanent_failures_not_retried']}",
                ]
            )

        if by_error:
            lines.extend(["", "## Error Breakdown", ""])
            for etype, cnt in by_error.most_common():
                lines.append(f"- `{etype}`: {cnt}")

        lines.extend(["", "## Next Step", "", "STOP — awaiting user approval before starting Phase 4 preprocessing."])
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text("\n".join(lines), encoding="utf-8")
        return payload


if __name__ == "__main__":
    pm = PathManager.from_root()
    downloader = Phase3Downloader(pm, max_workers=4, per_host_delay_seconds=0.12)
    summary = downloader.run()
    print(
        f"Phase 3 Step 2 complete: selected={summary['total_selected']}, "
        f"valid={summary['total_downloaded_valid']}, "
        f"failed={summary['total_failed']}, "
        f"invalid={summary['total_invalid_images']}, "
        f"exact_dup={summary['total_exact_duplicates_skipped']}, "
        f"near_dup={summary['total_near_duplicates_flagged']}, "
        f"storage_mb={summary['actual_storage_mb']:.2f}"
    )
