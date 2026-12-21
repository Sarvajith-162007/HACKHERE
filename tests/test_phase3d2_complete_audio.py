"""Offline unit tests for Phase 3D-2 TSA retry selection and safeguards."""

from __future__ import annotations

import csv
from pathlib import Path

from src.dataset.phase3b_audio_expansion import EXCLUSION_HEADERS, PHASE3B_HEADERS
from src.dataset.phase3d2_complete_audio import select_tsa_retry_records
from src.utils.path_manager import PathManager


def test_select_tsa_retry_records_excludes_over_40mb_and_non_tsa(tmp_path: Path) -> None:
    pm = PathManager.from_root(tmp_path)
    pm.ensure_core_dirs()

    excl_rows = [
        {**{h: "" for h in EXCLUSION_HEADERS}, "candidate_id": "t_conn", "dataset_source": "audioBlast:TSA", "download_status": "failed", "licence_normalized": "CC-BY-SA", "reason": "ConnectionError: reset"},
        {**{h: "" for h in EXCLUSION_HEADERS}, "candidate_id": "t_big", "dataset_source": "audioBlast:TSA", "download_status": "failed", "licence_normalized": "CC-BY-SA", "reason": "exceeded_max_bytes:41943040"},
        {**{h: "" for h in EXCLUSION_HEADERS}, "candidate_id": "t_nc", "dataset_source": "audioBlast:TSA", "download_status": "excluded", "licence_normalized": "CC-BY-NC-SA", "reason": "licence_disallowed"},
        {**{h: "" for h in EXCLUSION_HEADERS}, "candidate_id": "i_conn", "dataset_source": "iNaturalist_Sound", "download_status": "failed", "licence_normalized": "CC-BY", "reason": "ConnectionError"},
    ]
    with (pm.reports_dir / "phase3c_audio_exclusions.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=EXCLUSION_HEADERS)
        w.writeheader()
        w.writerows(excl_rows)

    man_rows = [
        {**{h: "" for h in PHASE3B_HEADERS}, "candidate_id": "t_conn", "dataset_source": "audioBlast:TSA", "licence_normalized": "CC-BY-SA", "scientific_name": "Axis axis"},
        {**{h: "" for h in PHASE3B_HEADERS}, "candidate_id": "t_big", "dataset_source": "audioBlast:TSA", "licence_normalized": "CC-BY-SA", "scientific_name": "Panthera pardus"},
    ]
    with (pm.metadata_dir / "phase3c_audio_manifest.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PHASE3B_HEADERS)
        w.writeheader()
        w.writerows(man_rows)

    retries, big = select_tsa_retry_records(pm)
    assert [r["candidate_id"] for r in retries] == ["t_conn"]
    assert [r["candidate_id"] for r in big] == ["t_big"]
