"""Tests for Stage 8A Western Ghats soundscape pipeline."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src.dataset.phase8_soundscape_segments import run_phase8_segmentation
from src.training.phase8_multilabel_eval import (
    _aggregate_recording_level,
    _calibrate_threshold,
    _compute_multilabel_metrics,
)

ROOT = Path(__file__).resolve().parents[1]


def test_stage8_segmentation_qc_invariants() -> None:
    qc_path = ROOT / "datasets" / "phase8" / "segments" / "soundscape_segmentation_qc.json"
    if not qc_path.exists():
        pytest.skip("Stage 8A segmentation QC not yet generated")
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    assert qc["total_valid_segments"] == 16581
    assert qc["multilabel_segments_gt1_species"] == 2244
    assert qc["unique_recordings_represented"] == 1114
    assert qc["unique_sites_represented"] == 45
    assert qc["exclusions"]["invalid_zero_or_negative_duration"] == 761
    assert qc["exclusions"]["unmapped_species:????"] == 22


def test_stage8_segments_preserve_time_frequency_and_multilabel() -> None:
    seg_csv = ROOT / "datasets" / "phase8" / "segments" / "soundscape_segments.csv"
    if not seg_csv.exists():
        pytest.skip("Stage 8A segments CSV not yet generated")
    with seg_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = [next(reader) for _ in range(10)]
    assert len(rows) == 10
    assert any(int(r["num_species"]) >= 2 and "|" in r["ebird_codes"] for r in rows)
    assert float(rows[0]["min_low_freq_hz"]) > 0.0
    assert float(rows[0]["max_high_freq_hz"]) >= float(rows[0]["min_low_freq_hz"])
    assert all("????" not in r["ebird_codes"] for r in rows)


def test_stage8_split_leakage_prevention() -> None:
    leak_path = ROOT / "datasets" / "phase8" / "reports" / "phase8_split_leakage_report.json"
    if not leak_path.exists():
        pytest.skip("Stage 8A split leakage report not yet generated")
    leak = json.loads(leak_path.read_text(encoding="utf-8"))
    assert leak["cross_dataset_sha256_duplicates_vs_stage1_7"] == 0
    for regime in ("recording_heldout", "site_heldout"):
        assert leak[regime]["leakage_check_passed"] is True
        split_dir = ROOT / "datasets" / "phase8" / "splits" / regime
        groups = {}
        group_col = leak[regime]["group_column"]
        for split_name in ("train", "validation", "test"):
            with (split_dir / f"{split_name}.csv").open("r", encoding="utf-8", newline="") as f:
                groups[split_name] = {r[group_col] for r in csv.DictReader(f)}
        assert groups["train"].isdisjoint(groups["validation"])
        assert groups["train"].isdisjoint(groups["test"])
        assert groups["validation"].isdisjoint(groups["test"])


def test_stage8_annotation_parsing_and_invalid_exclusions(tmp_path: Path) -> None:
    # Build minimal synthetic soundscape directory
    sound_dir = tmp_path / "datasets" / "audio" / "soundscape_data"
    sound_dir.mkdir(parents=True)
    # Create a silent 10s FLAC file at 32000 Hz
    import soundfile as sf

    audio = np.zeros(32000 * 10, dtype=np.float32)
    sf.write(sound_dir / "WGH_0001_001_20200101_060000.flac", audio, 32000)
    (sound_dir / "species.csv").write_text(
        "Species eBird Code,Scientific Name,Common Name\n"
        "rewbul,Pycnonotus jocosus,Red-whiskered Bulbul\n"
        "grewar3,Phylloscopus trochiloides,Greenish Warbler\n",
        encoding="utf-8",
    )
    (sound_dir / "annotation.csv").write_text(
        "Filename,Start Time (s),End Time (s),Low Freq (Hz),High Freq (Hz),Species eBird Code\n"
        "WGH_0001_001_20200101_060000.flac,1.0,4.0,1200,4500,rewbul\n"
        "WGH_0001_001_20200101_060000.flac,2.0,6.0,2000,6000,grewar3\n"
        "WGH_0001_001_20200101_060000.flac,3.0,3.0,1000,2000,rewbul\n"
        "WGH_0001_001_20200101_060000.flac,5.0,8.0,1000,2000,????\n",
        encoding="utf-8",
    )
    qc = run_phase8_segmentation(root_dir=tmp_path)
    assert qc["exclusions"]["invalid_zero_or_negative_duration"] == 1
    assert qc["exclusions"]["unmapped_species:????"] == 1
    assert qc["total_valid_segments"] == 2
    assert qc["multilabel_segments_gt1_species"] == 1


def test_stage8_multilabel_calibration_and_recording_aggregation() -> None:
    Y_seg = np.array(
        [
            [1, 0],
            [0, 1],
            [0, 0],
            [1, 1],
        ],
        dtype=np.int32,
    )
    P_seg = np.array(
        [
            [0.9, 0.1],
            [0.2, 0.8],
            [0.1, 0.1],
            [0.85, 0.75],
        ],
        dtype=np.float32,
    )
    recs = ["recA.flac", "recA.flac", "recB.flac", "recB.flac"]
    thresh, val_f1 = _calibrate_threshold(Y_seg, P_seg)
    assert 0.1 <= thresh <= 0.85
    assert val_f1 > 0.9

    ordered_recs, Y_rec, P_rec = _aggregate_recording_level(recs, Y_seg, P_seg)
    assert ordered_recs == ["recA.flac", "recB.flac"]
    assert Y_rec.tolist() == [[1, 1], [1, 1]]
    assert np.allclose(P_rec[0], [0.9, 0.8])
    assert np.allclose(P_rec[1], [0.85, 0.75])

    metrics = _compute_multilabel_metrics(
        Y_rec,
        P_rec,
        threshold=0.5,
        eligible_species=["sp1", "sp2"],
        species_lookup={"sp1": {"scientific_name": "Sp one", "common_name": "One"}},
        rec_names=ordered_recs,
    )
    assert metrics["macro_f1"] == 1.0
    assert metrics["macro_ap"] == 1.0
    assert metrics["per_species"]["sp1"]["support"] == 2


def test_stage8_embedding_provenance_if_present() -> None:
    bn_meta = ROOT / "datasets" / "phase8" / "embeddings" / "birdnet" / "birdnet_extraction_meta.json"
    pv_meta = ROOT / "datasets" / "phase8" / "embeddings" / "perch" / "perch_extraction_meta.json"
    if not bn_meta.exists() or not pv_meta.exists():
        pytest.skip("Stage 8A embeddings not yet extracted")
    bn = json.loads(bn_meta.read_text(encoding="utf-8"))
    pv = json.loads(pv_meta.read_text(encoding="utf-8"))
    assert bn["embedding_dim"] == 1280
    assert pv["embedding_dim"] == 1536
    assert bn["total_segments"] == 16581
    assert pv["total_segments"] == 16581
