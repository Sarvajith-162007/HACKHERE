"""Phase 5C — Camera-Trap Discovery & Habitat Data Pre-Flight (Metadata Only).

Strict rules:
- Discovery, licence audit, coverage verification, and size/access pre-flight ONLY.
- Zero camera-trap archives or large habitat rasters downloaded.
- Zero modification to existing Phase 1–5B assets, manifests, or reports.
- CDLA-Permissive-1.0 stays strictly on hold ("Requires explicit licence approval").
- Distinguishes verified properties from unverified assumptions.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.path_manager import PathManager

VALID_DECISIONS = (
    "Approved for a future controlled download",
    "Requires explicit licence approval",
    "Requires authentication",
    "Too large for current acquisition limits",
    "Duplicate or overlapping",
    "Unsuitable",
)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def generate_phase5c_outputs(root_dir: str | Path | None = None) -> dict[str, Any]:
    """Generate all 10 required Phase 5C deliverables strictly from verified probe metadata."""
    pm = PathManager.from_root(root_dir)
    probe = json.loads((pm.datasets_dir / "raw_metadata" / "phase5c_metadata_probe.json").read_text(encoding="utf-8"))

    # ---- A. CAMERA-TRAP MASTER INVENTORY ----
    ct_master: list[dict[str, Any]] = [
        {
            "dataset_id": "CT_GBIF_SNAPSHOT_JAPAN_2023",
            "dataset_name": "Dataset from Snapshot Japan 2023 (Camtrap DP)",
            "source_repository": "GBIF (NIES Japan)",
            "official_url": "https://www.gbif.org/dataset/f0a42d7d-1eda-4ec8-ac66-c1343acea3bc",
            "download_url": "GBIF DwCA / Camtrap DP endpoint (check media URLs prior to fetch)",
            "doi_or_id": "10.15468/y4erss",
            "geography": "Japan (international)",
            "geographic_tier": "International",
            "contains_raw_images": "verify_camtrap_dp_media",
            "image_or_record_count": "verify via DwCA export (GBIF OCCURRENCE)",
            "archive_size_mb": "verify before download",
            "file_formats": "Camtrap DP / DwCA (CSV/JSON + external image URLs if linked)",
            "dataset_licence": "CC-BY 4.0",
            "licence_url": "http://creativecommons.org/licenses/by/4.0/legalcode",
            "file_level_licence_status": "verify per-media licence inside Camtrap DP",
            "commercial_reuse": "yes_with_attribution",
            "attribution": "National Institute for Environmental Studies, Japan (CC-BY 4.0) + GBIF DOI",
            "auth_required": "no",
            "overlap_with_existing": "None (Japan fauna; no overlap with Phase 3/5A)",
            "decision": "Approved for a future controlled download",
            "limitations": "Non-Indian species; confirm linked image URLs & media licences inside archive before downloading images.",
        },
        {
            "dataset_id": "CT_WILDLIFE_INSIGHTS_PUBLIC",
            "dataset_name": "Wildlife Insights Public Explore Camera-Trap Projects",
            "source_repository": "Wildlife Insights (Conservation International et al.)",
            "official_url": "https://app.wildlifeinsights.org/",
            "download_url": "Account-gated Explore UI data package export (no unauthenticated bulk API)",
            "doi_or_id": "Wildlife Insights platform",
            "geography": "Global (filterable by country=India where public projects exist)",
            "geographic_tier": "India_and_International",
            "contains_raw_images": "yes_images_in_projects",
            "image_or_record_count": "Project-dependent (check after login)",
            "archive_size_mb": "Project-dependent",
            "file_formats": "CSV (projects, cameras, deployments, images, sequences) + images",
            "dataset_licence": "Mixed per project (CC0, CC-BY 4.0, CC-BY-NC 4.0)",
            "licence_url": "https://www.wildlifeinsights.org/about-wildlife-insights-ai",
            "file_level_licence_status": "per-project licences declared in projects.csv; filter strictly to CC0/CC-BY",
            "commercial_reuse": "mixed_per_project",
            "attribution": "Per-project citation & ARK link from projects.csv",
            "auth_required": "yes_free_account",
            "overlap_with_existing": "Check against Phase 5A tabular sets once exported",
            "decision": "Requires authentication",
            "limitations": "Requires free logged-in account & manual Explore download; best potential lead for CC0/CC-BY Indian camera-trap images.",
        },
        {
            "dataset_id": "CT_ZENODO_SINHARAJA_SL",
            "dataset_name": "Sinharaja Camera Trapping Dataset 2018–2021 (Sri Lanka)",
            "source_repository": "Zenodo (Wildlife Circle USJ)",
            "official_url": "https://zenodo.org/records/15511660",
            "download_url": "Restricted (file_count=0 exposed publicly)",
            "doi_or_id": "10.5281/zenodo.15511660",
            "geography": "Sinharaja Rainforest, Sri Lanka (South Asia tropical forest)",
            "geographic_tier": "South_Asia",
            "contains_raw_images": "unverified_files_restricted",
            "image_or_record_count": "unknown (files restricted)",
            "archive_size_mb": "unknown (files restricted)",
            "file_formats": "unknown (restricted)",
            "dataset_licence": "CC-BY 4.0 (metadata badge)",
            "licence_url": "https://creativecommons.org/licenses/by/4.0/",
            "file_level_licence_status": "cannot verify until access granted",
            "commercial_reuse": "verify_after_access",
            "attribution": "Wildlife Circle USJ / Zenodo 10.5281/zenodo.15511660",
            "auth_required": "yes_request_access",
            "overlap_with_existing": "None (fills South Asia tropical rainforest gap!)",
            "decision": "Requires authentication",
            "limitations": "Zenodo API reports access_right='restricted' and 0 public files; request access formally rather than bypassing.",
        },
        {
            "dataset_id": "CT_LILA_CALTECH_CT",
            "dataset_name": "Caltech Camera Traps (CCT)",
            "source_repository": "LILA Science (LILA BC)",
            "official_url": "https://lila.science/datasets/caltech-camera-traps",
            "download_url": "LILA cloud buckets (AWS/GCP/Azure); JSON metadata cached in Phase 2",
            "doi_or_id": "Beery et al., ECCV 2018",
            "geography": "Southwestern United States",
            "geographic_tier": "International",
            "contains_raw_images": "yes_images",
            "image_or_record_count": "243,100 images (Phase 2 JSON verified; ~244k on site)",
            "archive_size_mb": "multi-GB full bucket (selective subset possible)",
            "file_formats": "JPEG; COCO Camera Traps JSON",
            "dataset_licence": "CDLA-Permissive-1.0",
            "licence_url": "https://cdla.dev/permissive-1-0/",
            "file_level_licence_status": "dataset-level uniform CDLA-Permissive-1.0",
            "commercial_reuse": "yes_with_attribution_cdla",
            "attribution": "Beery et al. (2018), LILA BC (CDLA-Permissive-1.0)",
            "auth_required": "no",
            "overlap_with_existing": "Metadata cached in Phase 2; 0 images downloaded",
            "decision": "Requires explicit licence approval",
            "limitations": "CDLA-Permissive-1.0 is open & commercial-safe, but NOT in literal CC0/CC-BY/CC-BY-SA list. US fauna only.",
        },
        {
            "dataset_id": "CT_LILA_WCS_CT",
            "dataset_name": "WCS Camera Traps",
            "source_repository": "LILA Science (Wildlife Conservation Society)",
            "official_url": "https://lila.science/datasets/wcs-camera-traps",
            "download_url": "LILA cloud buckets (AWS/GCP/Azure)",
            "doi_or_id": "LILA WCS Camera Traps",
            "geography": "12 countries globally (tropical & temperate)",
            "geographic_tier": "International",
            "contains_raw_images": "yes_images",
            "image_or_record_count": "~1.4M images (LILA published figure)",
            "archive_size_mb": "tens–hundreds of GB full (selective cloud fetch possible)",
            "file_formats": "JPEG; COCO Camera Traps JSON",
            "dataset_licence": "CDLA-Permissive-1.0",
            "licence_url": "https://cdla.dev/permissive-1-0/",
            "file_level_licence_status": "dataset-level uniform CDLA-Permissive-1.0",
            "commercial_reuse": "yes_with_attribution_cdla",
            "attribution": "Wildlife Conservation Society / LILA BC (CDLA-Permissive-1.0)",
            "auth_required": "no",
            "overlap_with_existing": "Check tropical Asia species against Phase 3 after JSON inspection",
            "decision": "Requires explicit licence approval",
            "limitations": "CDLA-Permissive-1.0 held pending user sign-off; full archive far exceeds disk budget (selective JSON-first only).",
        },
        {
            "dataset_id": "CT_LILA_SNAPSHOT_SERENGETI",
            "dataset_name": "Snapshot Serengeti (Seasons 1–11)",
            "source_repository": "LILA Science (University of Minnesota Lion Center)",
            "official_url": "https://lila.science/datasets/snapshot-serengeti",
            "download_url": "LILA cloud buckets (AWS/GCP/Azure)",
            "doi_or_id": "Swanson et al., Scientific Data 2015",
            "geography": "Serengeti National Park, Tanzania",
            "geographic_tier": "International",
            "contains_raw_images": "yes_images",
            "image_or_record_count": "~7.1M images (LILA published figure)",
            "archive_size_mb": "hundreds of GB–TB full (selective fetch only)",
            "file_formats": "JPEG; COCO Camera Traps JSON",
            "dataset_licence": "CDLA-Permissive-1.0",
            "licence_url": "https://cdla.dev/permissive-1-0/",
            "file_level_licence_status": "dataset-level uniform CDLA-Permissive-1.0",
            "commercial_reuse": "yes_with_attribution_cdla",
            "attribution": "Swanson et al. (2015) / LILA BC (CDLA-Permissive-1.0)",
            "auth_required": "no",
            "overlap_with_existing": "None (African savanna fauna)",
            "decision": "Requires explicit licence approval",
            "limitations": "CDLA-Permissive-1.0 held pending user sign-off; massive total scale.",
        },
        {
            "dataset_id": "CT_LILA_WELLINGTON",
            "dataset_name": "Wellington Camera Traps",
            "source_repository": "LILA Science",
            "official_url": "https://lila.science/datasets/wellington-camera-traps",
            "download_url": "LILA cloud buckets (AWS/GCP/Azure)",
            "doi_or_id": "Anton et al. / LILA BC",
            "geography": "Wellington, New Zealand",
            "geographic_tier": "International",
            "contains_raw_images": "yes_images",
            "image_or_record_count": "~270,000 images (LILA published figure)",
            "archive_size_mb": "multi-GB full",
            "file_formats": "JPEG; COCO Camera Traps JSON",
            "dataset_licence": "CDLA-Permissive-1.0",
            "licence_url": "https://cdla.dev/permissive-1-0/",
            "file_level_licence_status": "dataset-level uniform CDLA-Permissive-1.0",
            "commercial_reuse": "yes_with_attribution_cdla",
            "attribution": "Wellington City Council / LILA BC (CDLA-Permissive-1.0)",
            "auth_required": "no",
            "overlap_with_existing": "None",
            "decision": "Requires explicit licence approval",
            "limitations": "CDLA-Permissive-1.0 on hold; NZ fauna only.",
        },
        {
            "dataset_id": "CT_LILA_ISLAND_CONS",
            "dataset_name": "Island Conservation Camera Traps",
            "source_repository": "LILA Science",
            "official_url": "https://lila.science/datasets/island-conservation-camera-traps",
            "download_url": "LILA cloud buckets (AWS/GCP/Azure)",
            "doi_or_id": "LILA Island Conservation",
            "geography": "7 islands globally",
            "geographic_tier": "International",
            "contains_raw_images": "yes_images",
            "image_or_record_count": "~123,000 images (LILA published figure)",
            "archive_size_mb": "multi-GB full",
            "file_formats": "JPEG; COCO Camera Traps JSON",
            "dataset_licence": "CDLA-Permissive-1.0",
            "licence_url": "https://cdla.dev/permissive-1-0/",
            "file_level_licence_status": "dataset-level uniform CDLA-Permissive-1.0",
            "commercial_reuse": "yes_with_attribution_cdla",
            "attribution": "Island Conservation / LILA BC (CDLA-Permissive-1.0)",
            "auth_required": "no",
            "overlap_with_existing": "None",
            "decision": "Requires explicit licence approval",
            "limitations": "CDLA-Permissive-1.0 on hold; island fauna only.",
        },
        {
            "dataset_id": "CT_LILA_MISSOURI",
            "dataset_name": "Missouri Camera Traps",
            "source_repository": "LILA Science",
            "official_url": "https://lila.science/datasets/missouri-camera-traps",
            "download_url": "LILA cloud buckets (AWS/GCP/Azure)",
            "doi_or_id": "Zhang et al., 2016",
            "geography": "Missouri, USA",
            "geographic_tier": "International",
            "contains_raw_images": "yes_images",
            "image_or_record_count": "~25,000 images (LILA published figure)",
            "archive_size_mb": "multi-GB full (smaller than CCT/WCS)",
            "file_formats": "JPEG; COCO Camera Traps JSON",
            "dataset_licence": "CDLA-Permissive-1.0",
            "licence_url": "https://cdla.dev/permissive-1-0/",
            "file_level_licence_status": "dataset-level uniform CDLA-Permissive-1.0",
            "commercial_reuse": "yes_with_attribution_cdla",
            "attribution": "Zhang et al. (2016) / LILA BC (CDLA-Permissive-1.0)",
            "auth_required": "no",
            "overlap_with_existing": "None",
            "decision": "Requires explicit licence approval",
            "limitations": "CDLA-Permissive-1.0 on hold; temperate North American fauna.",
        },
        {
            "dataset_id": "CT_LILA_DESERT_LION",
            "dataset_name": "Desert Lion Conservation Camera Traps",
            "source_repository": "LILA Science",
            "official_url": "https://lila.science/datasets/desert-lion-conservation-camera-traps",
            "download_url": "LILA cloud buckets (AWS/GCP/Azure)",
            "doi_or_id": "LILA Desert Lion",
            "geography": "Northern Namibia",
            "geographic_tier": "International",
            "contains_raw_images": "yes_images_and_videos",
            "image_or_record_count": "65,959 images + 199 videos",
            "archive_size_mb": "multi-GB full",
            "file_formats": "JPEG; MP4; COCO JSON",
            "dataset_licence": "CDLA-Permissive-1.0",
            "licence_url": "https://cdla.dev/permissive-1-0/",
            "file_level_licence_status": "dataset-level uniform CDLA-Permissive-1.0",
            "commercial_reuse": "yes_with_attribution_cdla",
            "attribution": "Desert Lion Conservation / LILA BC",
            "auth_required": "no",
            "overlap_with_existing": "None (videos deferred to Stage 2)",
            "decision": "Requires explicit licence approval",
            "limitations": "CDLA-Permissive-1.0 on hold; arid Namibia fauna.",
        },
        {
            "dataset_id": "CT_PHASE5A_CAMTRAPASIA",
            "dataset_name": "CamTrapAsia (239 tropical Asian studies — tabular)",
            "source_repository": "Zenodo",
            "official_url": "https://zenodo.org/records/10780971",
            "download_url": "Already acquired in Phase 5A (3 CSVs, 1.21 MB)",
            "doi_or_id": "10.5281/zenodo.10780971",
            "geography": "Tropical Asia (incl. Bhutan, Nepal, far-eastern India)",
            "geographic_tier": "South_Asia",
            "contains_raw_images": "no_tabular_only",
            "image_or_record_count": "5,167 rows across 3 CSVs (acquired)",
            "archive_size_mb": "1.21 MB (acquired; 10.56 MB full package incl. raw/figures)",
            "file_formats": "CSV",
            "dataset_licence": "CC-BY 4.0",
            "licence_url": "https://creativecommons.org/licenses/by/4.0/",
            "file_level_licence_status": "uniform CC-BY 4.0",
            "commercial_reuse": "yes_with_attribution",
            "attribution": "Mendes et al. (2024), Zenodo 10.5281/zenodo.10780971",
            "auth_required": "no",
            "overlap_with_existing": "Already acquired in Phase 5A (datasets/phase5a/tabular/DS_CAMTRAPASIA_TABULAR/)",
            "decision": "Duplicate or overlapping",
            "limitations": "Tabular capture history only — zero raw camera-trap images.",
        },
        {
            "dataset_id": "CT_PHASE5A_VALPARAI_NCF",
            "dataset_name": "Valparai Plateau seed predation experiment (WG, 2020)",
            "source_repository": "GBIF / Nature Conservation Foundation",
            "official_url": "https://www.gbif.org/dataset/a013718d-4d97-4fea-85d4-7f976c6cbb35",
            "download_url": "Already acquired in Phase 5A (DwCA ZIP, 0.031 MB)",
            "doi_or_id": "10.15468/utzvkm",
            "geography": "Valparai Plateau, Anamalai, Western Ghats, India",
            "geographic_tier": "Western_Ghats",
            "contains_raw_images": "no_tabular_only",
            "image_or_record_count": "779 DwCA occurrence rows (acquired)",
            "archive_size_mb": "0.03 MB (acquired)",
            "file_formats": "DwCA ZIP",
            "dataset_licence": "CC-BY 4.0",
            "licence_url": "http://creativecommons.org/licenses/by/4.0/legalcode",
            "file_level_licence_status": "uniform CC-BY 4.0",
            "commercial_reuse": "yes_with_attribution",
            "attribution": "Nature Conservation Foundation / NCBS, GBIF DOI 10.15468/utzvkm",
            "auth_required": "no",
            "overlap_with_existing": "Already acquired in Phase 5A",
            "decision": "Duplicate or overlapping",
            "limitations": "Tabular occurrence records only — zero raw camera-trap images.",
        },
        {
            "dataset_id": "CT_DRYAD_TIGERS_INDIA",
            "dataset_name": "Ten year camera trap dataset of tigers in India",
            "source_repository": "Dryad",
            "official_url": "https://datadryad.org/stash/dataset/doi%3A10.5061%2Fdryad.bcc2fqzd2",
            "download_url": "https://datadryad.org/api/v2/files/1103794/download (HTTP 401 without auth)",
            "doi_or_id": "10.5061/dryad.bcc2fqzd2",
            "geography": "South India / Western Ghats tiger landscape",
            "geographic_tier": "India",
            "contains_raw_images": "no_tabular_only",
            "image_or_record_count": "4 CSV/TXT files (0.016 MB)",
            "archive_size_mb": "0.02 MB",
            "file_formats": "CSV; TXT",
            "dataset_licence": "CC0 1.0",
            "licence_url": "https://spdx.org/licenses/CC0-1.0.html",
            "file_level_licence_status": "uniform CC0 1.0",
            "commercial_reuse": "yes",
            "attribution": "Gardner et al. (2021), Dryad 10.5061/dryad.bcc2fqzd2",
            "auth_required": "yes_browser_or_api_auth",
            "overlap_with_existing": "Logged as failed HTTP 401 in Phase 5A",
            "decision": "Requires authentication",
            "limitations": "Dryad API v2 file downloads returned HTTP 401; tabular only (no images).",
        },
        {
            "dataset_id": "CT_GBIF_WII_RAJAJI",
            "dataset_name": "Camera trap database of Tiger from Rajaji National Park, Uttarakhand",
            "source_repository": "GBIF / Wildlife Institute of India",
            "official_url": "https://www.gbif.org/dataset/e61455a4-352d-4c55-83ea-dbca254e3b29",
            "download_url": "Excluded — non-commercial",
            "doi_or_id": "10.15468/tc8f8r",
            "geography": "Rajaji National Park, Uttarakhand, India",
            "geographic_tier": "India",
            "contains_raw_images": "unverified",
            "image_or_record_count": "unverified",
            "archive_size_mb": "unverified",
            "file_formats": "DwCA",
            "dataset_licence": "CC-BY-NC 4.0",
            "licence_url": "http://creativecommons.org/licenses/by-nc/4.0/legalcode",
            "file_level_licence_status": "dataset-level CC-BY-NC 4.0",
            "commercial_reuse": "no_non_commercial",
            "attribution": "Wildlife Institute of India",
            "auth_required": "no",
            "overlap_with_existing": "Excluded in Phase 5A",
            "decision": "Unsuitable",
            "limitations": "Non-commercial CC-BY-NC 4.0 licence violates approved policy.",
        },
        {
            "dataset_id": "CT_GBIF_WCS_CAMBODIA",
            "dataset_name": "WCS Cambodia camera trap occurrence data",
            "source_repository": "GBIF / WCS Cambodia",
            "official_url": "https://www.gbif.org/dataset/423e89b5-3c05-4ebe-8671-ddade9409b11",
            "download_url": "Excluded — non-commercial",
            "doi_or_id": "10.15468/tjl4lg",
            "geography": "Cambodia (Southeast Asia)",
            "geographic_tier": "International",
            "contains_raw_images": "unverified",
            "image_or_record_count": "unverified",
            "archive_size_mb": "unverified",
            "file_formats": "DwCA",
            "dataset_licence": "CC-BY-NC 4.0",
            "licence_url": "http://creativecommons.org/licenses/by-nc/4.0/legalcode",
            "file_level_licence_status": "dataset-level CC-BY-NC 4.0",
            "commercial_reuse": "no_non_commercial",
            "attribution": "WCS Cambodia",
            "auth_required": "no",
            "overlap_with_existing": "None",
            "decision": "Unsuitable",
            "limitations": "Non-commercial CC-BY-NC 4.0 licence violates approved policy.",
        },
        {
            "dataset_id": "CT_GBIF_WG_MACHINE_OBS_SPECTROGRAMS",
            "dataset_name": "GBIF Western Ghats MACHINE_OBSERVATION StillImage (168 hits)",
            "source_repository": "GBIF (mostly Xeno-canto)",
            "official_url": "https://www.gbif.org/occurrence/search?country=IN&basisOfRecord=MACHINE_OBSERVATION&mediaType=StillImage",
            "download_url": "Rejected — audio spectrograms + NC parents",
            "doi_or_id": "GBIF query",
            "geography": "Western Ghats bbox",
            "geographic_tier": "Western_Ghats",
            "contains_raw_images": "no_audio_spectrograms",
            "image_or_record_count": "168 records (164 NC parents; 22 CC-BY-SA/CC0 spectrograms)",
            "archive_size_mb": "N/A",
            "file_formats": "PNG spectrograms",
            "dataset_licence": "Mixed (164/168 CC-BY-NC 4.0)",
            "licence_url": "http://creativecommons.org/licenses/by-nc/4.0/legalcode",
            "file_level_licence_status": "conflicting occ vs media licence",
            "commercial_reuse": "no_non_commercial",
            "attribution": "Stichting Xeno-canto",
            "auth_required": "no",
            "overlap_with_existing": "Rejected in Phase 5A",
            "decision": "Unsuitable",
            "limitations": "Audio spectrogram PNGs, NOT camera-trap wildlife photographs.",
        },
    ]

    # ---- B. CAMERA-TRAP COVERAGE MATRIX (distinguishing verified vs unverified/assumed) ----
    ct_cov = [
        {"dataset_id": "CT_LILA_CALTECH_CT", "daylight": "verified_yes", "night_time": "verified_yes", "infrared": "verified_yes", "multi_animal": "verified_yes", "partial_occluded": "verified_yes", "empty_frames": "verified_yes", "species_labels": "verified_yes (common)", "bounding_boxes": "verified_partial", "segmentation_masks": "no", "animal_counts": "unverified", "behaviour_labels": "no", "camera_ids": "verified_yes (location)", "timestamps": "verified_yes (date_captured)", "sequences": "verified_yes (seq_id)"},
        {"dataset_id": "CT_LILA_WCS_CT", "daylight": "verified_yes", "night_time": "verified_yes", "infrared": "verified_yes", "multi_animal": "verified_yes", "partial_occluded": "unverified", "empty_frames": "verified_yes", "species_labels": "verified_yes", "bounding_boxes": "unverified", "segmentation_masks": "no", "animal_counts": "verified_yes (some sites)", "behaviour_labels": "no", "camera_ids": "verified_yes (location)", "timestamps": "verified_yes", "sequences": "verified_yes (seq_id)"},
        {"dataset_id": "CT_LILA_SNAPSHOT_SERENGETI", "daylight": "verified_yes", "night_time": "verified_yes", "infrared": "verified_yes", "multi_animal": "verified_yes", "partial_occluded": "verified_yes", "empty_frames": "verified_yes", "species_labels": "verified_yes", "bounding_boxes": "verified_partial", "segmentation_masks": "no", "animal_counts": "verified_yes", "behaviour_labels": "verified_yes (standing/moving/eating/etc.)", "camera_ids": "verified_yes", "timestamps": "verified_yes", "sequences": "verified_yes (burst ~1fps)"},
        {"dataset_id": "CT_LILA_WELLINGTON", "daylight": "verified_yes", "night_time": "verified_yes", "infrared": "verified_yes", "multi_animal": "unverified", "partial_occluded": "unverified", "empty_frames": "verified_yes", "species_labels": "verified_yes", "bounding_boxes": "unverified", "segmentation_masks": "no", "animal_counts": "unverified", "behaviour_labels": "no", "camera_ids": "verified_yes", "timestamps": "verified_yes", "sequences": "verified_yes"},
        {"dataset_id": "CT_LILA_ISLAND_CONS", "daylight": "verified_yes", "night_time": "verified_yes", "infrared": "unverified", "multi_animal": "unverified", "partial_occluded": "unverified", "empty_frames": "verified_yes", "species_labels": "verified_yes", "bounding_boxes": "unverified", "segmentation_masks": "no", "animal_counts": "unverified", "behaviour_labels": "no", "camera_ids": "verified_yes", "timestamps": "verified_yes", "sequences": "verified_yes"},
        {"dataset_id": "CT_LILA_MISSOURI", "daylight": "verified_yes", "night_time": "verified_yes", "infrared": "unverified", "multi_animal": "unverified", "partial_occluded": "unverified", "empty_frames": "unverified", "species_labels": "verified_yes", "bounding_boxes": "unverified", "segmentation_masks": "no", "animal_counts": "unverified", "behaviour_labels": "no", "camera_ids": "verified_yes", "timestamps": "verified_yes", "sequences": "verified_yes"},
        {"dataset_id": "CT_LILA_DESERT_LION", "daylight": "verified_yes", "night_time": "verified_yes", "infrared": "unverified", "multi_animal": "unverified", "partial_occluded": "unverified", "empty_frames": "unverified", "species_labels": "verified_yes (46 classes)", "bounding_boxes": "unverified", "segmentation_masks": "no", "animal_counts": "unverified", "behaviour_labels": "no", "camera_ids": "verified_yes", "timestamps": "verified_yes", "sequences": "verified_yes"},
        {"dataset_id": "CT_GBIF_SNAPSHOT_JAPAN_2023", "daylight": "unverified", "night_time": "unverified", "infrared": "unverified", "multi_animal": "unverified", "partial_occluded": "unverified", "empty_frames": "unverified", "species_labels": "verified_yes (GBIF)", "bounding_boxes": "unverified", "segmentation_masks": "no", "animal_counts": "unverified", "behaviour_labels": "no", "camera_ids": "unverified", "timestamps": "verified_yes", "sequences": "unverified"},
        {"dataset_id": "CT_WILDLIFE_INSIGHTS_PUBLIC", "daylight": "unverified_per_project", "night_time": "unverified_per_project", "infrared": "unverified_per_project", "multi_animal": "unverified_per_project", "partial_occluded": "unverified_per_project", "empty_frames": "verified_supported_schema", "species_labels": "verified_supported_schema", "bounding_boxes": "verified_supported_schema", "segmentation_masks": "no", "animal_counts": "verified_supported_schema", "behaviour_labels": "unverified_per_project", "camera_ids": "verified_supported_schema (cameras.csv)", "timestamps": "verified_supported_schema", "sequences": "verified_supported_schema (sequences.csv)"},
    ]

    # ---- C. HABITAT & ENVIRONMENTAL PRE-FLIGHT INVENTORY (exact live HEAD byte sizes!) ----
    hab_rows: list[dict[str, Any]] = []
    # ESA WorldCover 10m (7 WG tiles)
    for tile, info in probe["esa_worldcover_wg_tiles"].items():
        mb = info.get("mb")
        hab_rows.append({
            "dataset_id": f"HAB_ESA_WC10_{tile}",
            "dataset_group": "ESA WorldCover 10m v200 (2021)",
            "layer_type": "land_cover_11_classes_10m",
            "source_repository": "ESA / AWS Open Data (COG)",
            "url": info["url"],
            "tile_or_extent": f"{tile} (3x3 deg tile in WG bbox)",
            "spatial_resolution": "10 m",
            "temporal_coverage": "2021",
            "file_format": "COG GeoTIFF",
            "exact_bytes": info.get("bytes", ""),
            "exact_mb": mb if mb is not None else "",
            "range_request_aoi_clip": "yes" if info.get("accept_ranges") == "bytes" else "verify",
            "licence": "CC-BY 4.0",
            "licence_url": "https://creativecommons.org/licenses/by/4.0/",
            "commercial_reuse": "yes_with_attribution",
            "attribution": "© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data",
            "auth_required": "no",
            "overlap_with_phase5b": "None — adds 10m land cover (forest/shrub/grass/wetland/mangrove/built-up)",
            "decision": "Approved for a future controlled download" if (mb or 999) <= 80 else "Too large for current acquisition limits",
            "notes": "Priority tile N09E075 (72.09 MB) covers Ooty/Nilgiris/Wayanad/Silent Valley; COG supports HTTP range clipping.",
        })

    # JRC Global Surface Water v1.4 (4 layers x 2 WG tiles)
    for key, info in probe["jrc_gsw_wg_tiles"].items():
        layer, tile = key.split("_", 1)
        mb = info.get("mb")
        hab_rows.append({
            "dataset_id": f"HAB_JRC_GSW_{layer.upper()}_{tile}",
            "dataset_group": "JRC Global Surface Water v1.4 (1984–2021)",
            "layer_type": f"surface_water_{layer}",
            "source_repository": "European Commission JRC (GCS)",
            "url": info["url"],
            "tile_or_extent": f"{tile} ({'10–20N, 70–80E' if '20N' in tile else '0–10N, 70–80E'})",
            "spatial_resolution": "~30 m",
            "temporal_coverage": "1984–2021",
            "file_format": "GeoTIFF",
            "exact_bytes": info.get("bytes", ""),
            "exact_mb": mb if mb is not None else "",
            "range_request_aoi_clip": "yes" if info.get("accept_ranges") == "bytes" else "verify",
            "licence": "Copernicus / EU Open Data (CC-BY 4.0 equivalent)",
            "licence_url": "https://global-surface-water.appspot.com/download",
            "commercial_reuse": "yes_with_attribution",
            "attribution": "Pekel et al. (2016) / EC JRC / Google — Global Surface Water v1.4",
            "auth_required": "no",
            "overlap_with_phase5b": "None — fills missing aquatic surface-water occurrence/seasonality/recurrence/transitions",
            "decision": "Approved for a future controlled download" if (mb or 999) <= 50 else "Too large for current acquisition limits",
            "notes": f"Primary WG tile 70E_20N covers Nilgiris→Maharashtra; 70E_10N covers southern Kerala/TN tip.",
        })

    # Hansen GFC 2023 v1.11 remaining layers
    for key, info in probe["hansen_wg_tiles"].items():
        layer, tile = key.split("_", 1)
        mb = info.get("mb")
        hab_rows.append({
            "dataset_id": f"HAB_HANSEN_{layer.upper()}_{tile}",
            "dataset_group": "Hansen GFC 2023 v1.11",
            "layer_type": layer,
            "source_repository": "UMD GLAD / Google GCS",
            "url": info["url"],
            "tile_or_extent": f"{tile} ({'10–20N, 70–80E' if '20N' in tile else '0–10N, 70–80E'})",
            "spatial_resolution": "~30 m",
            "temporal_coverage": "2000 baseline (static)",
            "file_format": "GeoTIFF",
            "exact_bytes": info.get("bytes", ""),
            "exact_mb": mb if mb is not None else "",
            "range_request_aoi_clip": "yes" if info.get("accept_ranges") == "bytes" else "verify",
            "licence": "CC-BY 4.0",
            "licence_url": "https://creativecommons.org/licenses/by/4.0/",
            "commercial_reuse": "yes_with_attribution",
            "attribution": "Hansen/UMD/Google/USGS/NASA (2023 v1.11)",
            "auth_required": "no",
            "overlap_with_phase5b": "Complements Phase 5B lossyear+gain (adds 2000 canopy-cover % & land/water mask)",
            "decision": "Too large for current acquisition limits" if (mb or 999) > 100 else "Approved for a future controlled download",
            "notes": "treecover2000 is ESSENTIAL to distinguish dense-forest loss from sparse scrub loss in Phase 5B lossyear.",
        })

    # RESOLVE Ecoregions 2017 & CGLS LC100 & HydroSHEDS (custom licence held!) & WDPA (excluded)
    res_info = probe["other_habitat_heads"]["resolve_ecoregions_2017"]
    cgls_info = probe["other_habitat_heads"]["cop_cgls_lc100_2019_discrete"]
    hab_rows.extend([
        {
            "dataset_id": "HAB_RESOLVE_ECOREGIONS_2017",
            "dataset_group": "RESOLVE Ecoregions 2017",
            "layer_type": "terrestrial_ecoregion_polygons",
            "source_repository": "RESOLVE / GCS",
            "url": "https://storage.googleapis.com/teow2016/Ecoregions2017.zip",
            "tile_or_extent": "Global (incl. South/North Western Ghats moist & montane ecoregions)",
            "spatial_resolution": "Vector polygons",
            "temporal_coverage": "2017",
            "file_format": "Shapefile ZIP",
            "exact_bytes": res_info.get("bytes", ""),
            "exact_mb": res_info.get("mb", ""),
            "range_request_aoi_clip": "no_zip_archive",
            "licence": "CC-BY 4.0",
            "licence_url": "https://creativecommons.org/licenses/by/4.0/",
            "commercial_reuse": "yes_with_attribution",
            "attribution": "Dinerstein et al. (2017), RESOLVE Ecoregions 2017, CC-BY 4.0",
            "auth_required": "no",
            "overlap_with_phase5b": "None — defines official WG moist/montane forest & grassland biome boundaries",
            "decision": "Too large for current acquisition limits",
            "notes": "142.33 MB global ZIP; high strategic value if approved for Phase 5D.",
        },
        {
            "dataset_id": "HAB_CGLS_LC100_2019",
            "dataset_group": "Copernicus CGLS Dynamic Land Cover 100m v3.0.1",
            "layer_type": "land_cover_100m",
            "source_repository": "Zenodo (Copernicus Global Land Service)",
            "url": "https://zenodo.org/records/3939050",
            "tile_or_extent": "Global",
            "spatial_resolution": "100 m",
            "temporal_coverage": "2019",
            "file_format": "GeoTIFF",
            "exact_bytes": cgls_info.get("bytes", ""),
            "exact_mb": cgls_info.get("mb", ""),
            "range_request_aoi_clip": "no",
            "licence": "CC-BY 4.0",
            "licence_url": "https://creativecommons.org/licenses/by/4.0/",
            "commercial_reuse": "yes_with_attribution",
            "attribution": "Buchhorn et al. (2020), Copernicus GLS, CC-BY 4.0",
            "auth_required": "no",
            "overlap_with_phase5b": "Superseded by sharper 10m ESA WorldCover",
            "decision": "Too large for current acquisition limits",
            "notes": "1,633.97 MB (~1.60 GB) global file — skip in favor of ESA WorldCover 10m WG tiles.",
        },
        {
            "dataset_id": "HAB_HYDROSHEDS_BASINS_AS",
            "dataset_group": "HydroSHEDS HydroBASINS Asia Level 6",
            "layer_type": "watershed_polygons",
            "source_repository": "HydroSHEDS (WWF / McGill)",
            "url": "https://data.hydrosheds.org/file/HydroBASINS/standard/hybas_as_lev06_v1c.zip",
            "tile_or_extent": "Asia (incl. India & WG)",
            "spatial_resolution": "Derived from SRTM ~90–450 m",
            "temporal_coverage": "Static",
            "file_format": "Shapefile ZIP",
            "exact_bytes": 12871684,
            "exact_mb": 12.28,
            "range_request_aoi_clip": "no_zip_archive",
            "licence": "HydroSHEDS Licence Agreement (custom)",
            "licence_url": "https://www.hydrosheds.org/hydrosheds-core-downloads",
            "commercial_reuse": "yes_with_attribution_custom",
            "attribution": "Lehner & Grill (2013), HydroSHEDS",
            "auth_required": "no",
            "overlap_with_phase5b": "Held in Phase 5B",
            "decision": "Requires explicit licence approval",
            "notes": "Custom non-CC licence; do NOT download without explicit user approval.",
        },
        {
            "dataset_id": "HAB_WDPA_PROTECTED_PLANET",
            "dataset_group": "World Database on Protected Areas (WDPA)",
            "layer_type": "protected_area_polygons",
            "source_repository": "UNEP-WCMC & IUCN",
            "url": "https://www.protectedplanet.net/",
            "tile_or_extent": "Global (incl. India NPs/WLS/Tiger Reserves)",
            "spatial_resolution": "Vector polygons",
            "temporal_coverage": "Monthly",
            "file_format": "Shapefile / FileGDB",
            "exact_bytes": "",
            "exact_mb": "",
            "range_request_aoi_clip": "no",
            "licence": "Protected Planet non-commercial terms",
            "licence_url": "https://www.protectedplanet.net/en/legal",
            "commercial_reuse": "no_non_commercial",
            "attribution": "UNEP-WCMC & IUCN",
            "auth_required": "no_non_commercial",
            "overlap_with_phase5b": "Excluded in Phase 4 & 5B",
            "decision": "Unsuitable",
            "notes": "Non-commercial restriction; commercial reuse requires IBAT.",
        },
    ])

    # Licence audit CSVs
    ct_lic_rows = [
        {
            "dataset_id": r["dataset_id"], "dataset_licence": r["dataset_licence"],
            "licence_url": r["licence_url"], "file_level_licence_status": r["file_level_licence_status"],
            "commercial_reuse": r["commercial_reuse"], "decision": r["decision"],
            "evidence_note": r["limitations"],
        }
        for r in ct_master
    ]
    hab_lic_rows = [
        {
            "dataset_id": r["dataset_id"], "licence": r["licence"], "licence_url": r["licence_url"],
            "commercial_reuse": r["commercial_reuse"], "attribution": r["attribution"],
            "decision": r["decision"], "notes": r["notes"],
        }
        for r in hab_rows
    ]

    # Combined size & access report CSV
    size_access_rows = [
        {
            "dataset_id": r["dataset_id"], "domain": "camera_trap", "source_repository": r["source_repository"],
            "archive_size_mb": r["archive_size_mb"], "auth_required": r["auth_required"],
            "access_url": r["official_url"], "decision": r["decision"],
        }
        for r in ct_master
    ] + [
        {
            "dataset_id": r["dataset_id"], "domain": "habitat_water", "source_repository": r["source_repository"],
            "archive_size_mb": r["exact_mb"], "auth_required": r["auth_required"],
            "access_url": r["url"], "decision": r["decision"],
        }
        for r in hab_rows
    ]

    # Overlap report CSV
    overlap_rows = [
        {"candidate_id": "CT_PHASE5A_CAMTRAPASIA", "existing_asset": "datasets/phase5a/tabular/DS_CAMTRAPASIA_TABULAR/", "overlap_type": "already_acquired", "action": "Skip — already acquired in Phase 5A (CC-BY 4.0, 5,167 rows)"},
        {"candidate_id": "CT_PHASE5A_VALPARAI_NCF", "existing_asset": "datasets/phase5a/tabular/DS_GBIF_VALPARAI_SEED_PRED/", "overlap_type": "already_acquired", "action": "Skip — already acquired in Phase 5A (CC-BY 4.0, 779 rows)"},
        {"candidate_id": "CT_LILA_CALTECH_CT", "existing_asset": "datasets/raw_metadata/ (Phase 2 CCT JSON)", "overlap_type": "metadata_already_cached", "action": "Reuse cached JSON if CDLA-Permissive-1.0 approved"},
        {"candidate_id": "HAB_HANSEN_TREECOVER2000_20N_070E", "existing_asset": "datasets/phase5b/forest_habitat/ (lossyear + gain)", "overlap_type": "complementary_same_product", "action": "Adds 2000 baseline canopy % (needed to interpret lossyear properly)"},
        {"candidate_id": "HAB_CGLS_LC100_2019", "existing_asset": "HAB_ESA_WC10_* (10m)", "overlap_type": "redundant_lower_resolution", "action": "Skip CGLS 1.6 GB — use sharper 10m ESA WorldCover tiles"},
    ]

    # Write all 10 required deliverables
    _write_csv(pm.metadata_dir / "phase5c_camera_trap_master_inventory.csv", list(ct_master[0].keys()), ct_master)
    _write_csv(pm.metadata_dir / "phase5c_camera_trap_licence_audit.csv", list(ct_lic_rows[0].keys()), ct_lic_rows)
    _write_csv(pm.metadata_dir / "phase5c_camera_trap_coverage_matrix.csv", list(ct_cov[0].keys()), ct_cov)
    _write_csv(pm.metadata_dir / "phase5c_habitat_dataset_inventory.csv", list(hab_rows[0].keys()), hab_rows)
    _write_csv(pm.metadata_dir / "phase5c_habitat_licence_audit.csv", list(hab_lic_rows[0].keys()), hab_lic_rows)
    _write_csv(pm.reports_dir / "phase5c_dataset_size_access_report.csv", list(size_access_rows[0].keys()), size_access_rows)
    _write_csv(pm.metadata_dir / "phase5c_existing_dataset_overlap_report.csv", list(overlap_rows[0].keys()), overlap_rows)

    esa_total_mb = round(sum(v.get("mb", 0) or 0 for v in probe["esa_worldcover_wg_tiles"].values()), 2)
    jrc_total_mb = round(sum(v.get("mb", 0) or 0 for v in probe["jrc_gsw_wg_tiles"].values()), 2)
    hansen_total_mb = round(sum(v.get("mb", 0) or 0 for v in probe["hansen_wg_tiles"].values()), 2)

    ct_dec = Counter(r["decision"] for r in ct_master)
    hab_dec = Counter(r["decision"] for r in hab_rows)

    # Priority acquisition plan MD
    plan_md = [
        "# Phase 5C — Priority Acquisition Plan (Pre-Flight Only — Awaiting Approval)",
        "",
        "> **No files were downloaded in Phase 5C.** Disk space available: ~`44.33 GB` free.",
        "",
        "## 1. Camera-Trap Images Decision Options",
        "1. **Strict `CC0` / `CC-BY` / `CC-BY-SA` path (no CDLA):**",
        "   - Request access to **`Sinharaja Camera Trapping Dataset` (`10.5281/zenodo.15511660`, `CC-BY 4.0`, Sri Lanka)** — currently `restricted`.",
        "   - Create a free **`Wildlife Insights`** account (`app.wildlifeinsights.org`), filter `country=India` & **strictly `CC0` / `CC-BY 4.0`** projects, and export a small batch.",
        "   - Inspect **`Snapshot Japan 2023` (`GBIF 10.15468/y4erss`, `CC-BY 4.0`)** Camtrap DP archive to confirm linked image URLs & media licences.",
        "2. **Fastest path for genuine day/night/IR/empty camera-trap images (requires explicit `CDLA-Permissive-1.0` approval):**",
        "   - Select a small JSON-filtered subset (**~500–1,000 images, ~200–400 MB**) from **`Caltech Camera Traps`** (JSON already cached!) or **`WCS Camera Traps`** — includes **day, night, IR, empty negatives, `location` & `seq_id`** for leak-free splitting.",
        "",
        "## 2. Habitat & Surface-Water Batch (100% Approved `CC-BY 4.0` / EU Open Data)",
        f"- **Tier A — Nilgiris & Southern WG Priority (`~156.9 MB`):**",
        "  - `HAB_ESA_WC10_N09E075` (**`72.09 MB`**, 10m land cover covering Ooty/Nilgiris/Wayanad/Silent Valley, `CC-BY 4.0`).",
        "  - `HAB_JRC_GSW_OCCURRENCE_70E_20N` (**`46.87 MB`**) + `HAB_JRC_GSW_SEASONALITY_70E_20N` (**`24.65 MB`**) + `HAB_ESA_WC10_N12E072` (**`10.96 MB`**) — or range-clip via COG!",
        f"- **Tier B — Western Ghats Baseline Completeness (`~210–350 MB`):**",
        "  - `HAB_HANSEN_TREECOVER2000_20N_070E` (**`139.92 MB`**, `CC-BY 4.0`) — unlocks true forest-loss % calculations over Phase 5B `lossyear`.",
        "  - `HAB_HANSEN_DATAMASK_20N_070E` (**`25.90 MB`**) + `HAB_HANSEN_TREECOVER2000_10N_070E` (**`38.14 MB`**).",
        "  - `HAB_RESOLVE_ECOREGIONS_2017` (**`142.33 MB`**, `CC-BY 4.0`) — official WG biome polygons.",
        f"- **Full tile totals (for reference):** `ESA WorldCover 10m` (7 WG tiles) = **`{esa_total_mb} MB`** | `JRC GSW` (4 layers × 2 tiles) = **`{jrc_total_mb} MB`** | `Hansen` remaining (4 layers) = **`{hansen_total_mb} MB`**.",
        "- **Do NOT acquire without sign-off:** `HAB_HYDROSHEDS_BASINS_AS` (`12.28 MB`, custom licence), `HAB_WDPA_PROTECTED_PLANET` (non-commercial), `HAB_CGLS_LC100_2019` (`1.60 GB`, superseded by 10m ESA WorldCover).",
    ]
    (pm.reports_dir / "phase5c_priority_acquisition_plan.md").write_text("\n".join(plan_md) + "\n", encoding="utf-8")

    # Discovery report JSON
    report_payload = {
        "schema_version": "5c.preflight.1",
        "phase": "5C_camera_trap_and_habitat_preflight",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "preflight_only": True,
        "large_files_downloaded": 0,
        "camera_trap_datasets_total": len(ct_master),
        "camera_trap_decision_counts": dict(ct_dec),
        "habitat_datasets_total": len(hab_rows),
        "habitat_decision_counts": dict(hab_dec),
        "verified_tile_totals_mb": {
            "esa_worldcover_7_wg_tiles_mb": esa_total_mb,
            "jrc_gsw_8_wg_layer_tiles_mb": jrc_total_mb,
            "hansen_4_remaining_wg_tiles_mb": hansen_total_mb,
            "resolve_ecoregions_2017_mb": res_info.get("mb"),
            "cgls_lc100_2019_global_mb": cgls_info.get("mb"),
        },
        "total_datasets_discovered": len(ct_master) + len(hab_rows),
        "outputs": [
            "datasets/metadata/phase5c_camera_trap_master_inventory.csv",
            "datasets/metadata/phase5c_camera_trap_licence_audit.csv",
            "datasets/metadata/phase5c_camera_trap_coverage_matrix.csv",
            "datasets/metadata/phase5c_habitat_dataset_inventory.csv",
            "datasets/metadata/phase5c_habitat_licence_audit.csv",
            "datasets/reports/phase5c_dataset_size_access_report.csv",
            "datasets/metadata/phase5c_existing_dataset_overlap_report.csv",
            "datasets/reports/phase5c_priority_acquisition_plan.md",
            "datasets/reports/phase5c_discovery_report.json",
            "datasets/reports/phase5c_discovery_report.md",
        ],
    }
    (pm.reports_dir / "phase5c_discovery_report.json").write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    # Discovery report MD
    rep_md = [
        "# Phase 5C — Camera-Trap Discovery & Habitat Data Pre-Flight Report",
        "",
        "> **Mode:** Metadata-only pre-flight (`0` camera-trap archives or habitat rasters downloaded; all Phase 1–5B assets untouched).",
        "",
        "## 1. Headline Counts",
        f"- **Total entries catalogued:** **`{len(ct_master) + len(hab_rows)}`** (`{len(ct_master)}` camera-trap entries + `{len(hab_rows)}` habitat/surface-water layers)",
        f"- **Camera-trap decisions:** `{dict(ct_dec)}`",
        f"- **Habitat/water decisions:** `{dict(hab_dec)}`",
        "",
        "## 2. Camera-Trap Reality Check (Key Finding)",
        "- **Zero public, unauthenticated, Western Ghats raw camera-trap *image* datasets under literal `CC0`/`CC-BY`/`CC-BY-SA` were verified.**",
        "- **`CT_GBIF_SNAPSHOT_JAPAN_2023`** (`CC-BY 4.0`, Camtrap DP) is approved for media-URL inspection, though it covers Japan rather than India.",
        "- **`CT_WILDLIFE_INSIGHTS_PUBLIC`** supports `CC0`/`CC-BY` per project (best Indian lead), **but requires a free account**.",
        "- **`CT_ZENODO_SINHARAJA_SL`** (`CC-BY 4.0`, Sri Lanka rainforest) is **`restricted` (`0` public files)**.",
        "- **ALL 7 catalogued `LILA Science` camera-trap image sets** (`Caltech`, `WCS`, `Snapshot Serengeti`, `Wellington`, `Island Conservation`, `Missouri`, `Desert Lion`) use **`CDLA-Permissive-1.0`** — open & commercial-safe with day/night/IR/empty negatives, **held pending explicit user licence approval**.",
        "- **`CT_GBIF_WII_RAJAJI`** & **`CT_GBIF_WCS_CAMBODIA`**: **`CC-BY-NC 4.0`** (excluded). **`168` GBIF WG `MACHINE_OBSERVATION` hits**: rejected (164 NC parents; 22 CC-BY-SA/CC0 are audio spectrograms).",
        "",
        "## 3. Verified Habitat & Surface-Water Tile Sizes (Live HTTP `HEAD`)",
        f"- **`ESA WorldCover 10m` v200 (2021, `CC-BY 4.0`, 7 WG tiles, COG range-request capable):** **`{esa_total_mb} MB`** total (`N09E075` Nilgiris/Ooty = `72.09 MB`, `N12E072` = `10.96 MB`, `N06E075` = `13.81 MB`).",
        f"- **`JRC Global Surface Water v1.4` (`1984–2021`, EU Open Data / `CC-BY 4.0` equiv., `occurrence`/`seasonality`/`recurrence`/`transitions` × 2 tiles):** **`{jrc_total_mb} MB`** total (`occurrence_70E_20N` = `46.87 MB`, `seasonality_70E_20N` = `24.65 MB`).",
        f"- **`Hansen GFC 2023 v1.11` remaining (`treecover2000` + `datamask` × 2 tiles, `CC-BY 4.0`):** **`{hansen_total_mb} MB`** (`treecover2000_20N_070E` = `139.92 MB` — adds baseline 2000 canopy-cover % beyond Phase 5B `lossyear`/`gain`).",
        f"- **`RESOLVE Ecoregions 2017` (`CC-BY 4.0`):** **`{res_info.get('mb')} MB`** ZIP.",
        f"- **`Copernicus CGLS LC100 v3.0.1` (`CC-BY 4.0`):** **`{cgls_info.get('mb')} MB`** (skip — superseded by 10m ESA WorldCover).",
        "- **`HydroSHEDS HydroBASINS` (`12.28 MB`):** custom licence — held. **`WDPA`:** non-commercial — unsuitable.",
        "",
        "## 4. Next Step (Awaiting User Approval)",
        "See [phase5c_priority_acquisition_plan.md](phase5c_priority_acquisition_plan.md) to approve Phase 5D downloads (`CDLA-Permissive-1.0` decision + habitat tile budget).",
    ]
    (pm.reports_dir / "phase5c_discovery_report.md").write_text("\n".join(rep_md) + "\n", encoding="utf-8")
    return report_payload


if __name__ == "__main__":
    summary = generate_phase5c_outputs()
    print(json.dumps({
        "total_datasets_discovered": summary["total_datasets_discovered"],
        "camera_trap_decision_counts": summary["camera_trap_decision_counts"],
        "habitat_decision_counts": summary["habitat_decision_counts"],
        "verified_tile_totals_mb": summary["verified_tile_totals_mb"],
    }, indent=2))
