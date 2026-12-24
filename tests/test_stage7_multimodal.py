"""Offline tests for Stage 7 expanded splits, leakage checks, and multimodal endpoints."""

from __future__ import annotations

import csv
from pathlib import Path

from fastapi.testclient import TestClient

from app.backend.api import app


def test_stage7_expanded_splits_zero_leakage_and_stage1_preserved() -> None:
    root = Path(__file__).resolve().parents[1]
    p7_dir = root / "datasets" / "phase7" / "splits"
    if not (p7_dir / "expanded_audio_train.csv").exists():
        return

    seen_sha: dict[str, str] = {}
    seen_obs: dict[str, str] = {}
    total = 0
    for split_name in ("train", "validation", "test"):
        with (p7_dir / f"expanded_audio_{split_name}.csv").open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                total += 1
                sha = r["sha256"].strip().lower()
                if sha in seen_sha:
                    assert seen_sha[sha] == split_name
                seen_sha[sha] = split_name
                obs = r["external_inat_obs_id"].strip()
                if obs:
                    if obs in seen_obs:
                        assert seen_obs[obs] == split_name
                    seen_obs[obs] = split_name
    assert total == 181

    # Stage 1 test set (14 clips) must remain 100% inside expanded_audio_test.csv
    with (root / "datasets/splits/audio_test.csv").open(encoding="utf-8") as fh:
        s1_test_shas = {r["sha256"].strip().lower() for r in csv.DictReader(fh)}
    with (p7_dir / "expanded_audio_test.csv").open(encoding="utf-8") as fh:
        p7_test_shas = {r["sha256"].strip().lower() for r in csv.DictReader(fh)}
    assert s1_test_shas.issubset(p7_test_shas)


def test_api_paired_multimodal_endpoint() -> None:
    client = TestClient(app)
    r = client.get("/multimodal/paired")
    assert r.status_code == 200
    data = r.json()
    assert data["total"] == 23
    assert any(i["shared_inat_observation_id"] == "148511144" for i in data["items"])

    r404 = client.get("/multimodal/paired/nonexistent_999999")
    assert r404.status_code == 404
