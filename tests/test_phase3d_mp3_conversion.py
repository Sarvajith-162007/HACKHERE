"""Offline unit tests for Phase 3D-1 MP3 conversion, validation, and metadata preservation."""

from __future__ import annotations

import csv
import wave
from pathlib import Path

from src.dataset.phase3b_audio_expansion import PHASE3B_HEADERS
from src.dataset.phase3d_mp3_conversion import (
    load_unique_animal_sources,
    parse_mp3_frames,
    run_phase3d_mp3_conversion,
)
from src.preprocessing.image_validator import compute_sha256
from src.utils.path_manager import PathManager


def _make_cbr_mp3_bytes(frames: int = 10) -> bytes:
    # Valid MPEG-1 Layer III, 128 kbps, 44100 Hz, stereo frame header: 0xFF 0xFB 0x90 0x00
    # Frame length = int(144 * 128000 / 44100) = 417 bytes
    frame = b"\xff\xfb\x90\x00" + b"\x00" * 413
    return frame * frames


def test_parse_mp3_frames_validates_and_measures_duration(tmp_path: Path) -> None:
    mp3_path = tmp_path / "valid.mp3"
    mp3_path.write_bytes(_make_cbr_mp3_bytes(frames=20))
    info = parse_mp3_frames(mp3_path)
    assert info["is_valid_mp3"] is True
    assert info["frames"] == 20
    assert info["sample_rate_hz"] == 44100
    assert info["avg_bitrate_kbps"] == 128.0
    # 20 frames * 1152 samples / 44100 Hz = 0.522 s
    assert info["duration_seconds"] == round(20 * 1152 / 44100.0, 3)

    # With ID3v2 prefix
    id3_mp3 = tmp_path / "id3.mp3"
    id3_hdr = b"ID3\x03\x00\x00\x00\x00\x00\x0a" + b"\x00" * 10
    id3_mp3.write_bytes(id3_hdr + _make_cbr_mp3_bytes(frames=5))
    assert parse_mp3_frames(id3_mp3)["frames"] == 5

    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"not an mp3 file at all" * 10)
    assert parse_mp3_frames(bad)["is_valid_mp3"] is False


def test_load_unique_animal_sources_excludes_environmental_and_dups(tmp_path: Path) -> None:
    pm = PathManager.from_root(tmp_path)
    pm.ensure_core_dirs()
    animal_file = pm.datasets_dir / "audio" / "birds" / "pavo_cristatus" / "a1.mp3"
    animal_file.parent.mkdir(parents=True, exist_ok=True)
    animal_file.write_bytes(_make_cbr_mp3_bytes(10))
    env_file = pm.datasets_dir / "audio" / "environmental_background" / "e1.mp3"
    env_file.parent.mkdir(parents=True, exist_ok=True)
    env_file.write_bytes(_make_cbr_mp3_bytes(10))

    sha_a = compute_sha256(animal_file)
    sha_e = compute_sha256(env_file)

    rows = [
        {
            **{h: "" for h in PHASE3B_HEADERS},
            "candidate_id": "a1",
            "record_role": "animal_vocalisation",
            "biological_category": "birds",
            "scientific_name": "Pavo cristatus",
            "download_status": "downloaded_valid",
            "local_relative_path": pm.relative_posix(animal_file),
            "sha256": sha_a,
        },
        {
            **{h: "" for h in PHASE3B_HEADERS},
            "candidate_id": "a1_dup",
            "record_role": "animal_vocalisation",
            "biological_category": "birds",
            "scientific_name": "Pavo cristatus",
            "download_status": "downloaded_valid",
            "local_relative_path": pm.relative_posix(animal_file),
            "sha256": sha_a,
        },
        {
            **{h: "" for h in PHASE3B_HEADERS},
            "candidate_id": "e1",
            "record_role": "environmental_background",
            "biological_category": "environmental_background",
            "scientific_name": "environmental_background",
            "download_status": "downloaded_valid",
            "local_relative_path": pm.relative_posix(env_file),
            "sha256": sha_e,
        },
    ]
    man = pm.metadata_dir / "phase3c_audio_manifest.csv"
    with man.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PHASE3B_HEADERS)
        w.writeheader()
        w.writerows(rows)

    loaded = load_unique_animal_sources(pm)
    assert [r["candidate_id"] for r in loaded] == ["a1"]


def test_mp3_pipeline_copies_valid_mp3_verbatim_and_preserves_metadata(tmp_path: Path, monkeypatch) -> None:
    pm = PathManager.from_root(tmp_path)
    pm.ensure_core_dirs()
    orig_mp3 = pm.datasets_dir / "audio" / "birds" / "pavo_cristatus" / "inat_1.mp3"
    orig_mp3.parent.mkdir(parents=True, exist_ok=True)
    orig_mp3.write_bytes(_make_cbr_mp3_bytes(12))
    orig_sha = compute_sha256(orig_mp3)

    rows = [
        {
            **{h: "" for h in PHASE3B_HEADERS},
            "candidate_id": "inat_1",
            "record_role": "animal_vocalisation",
            "biological_category": "birds",
            "scientific_name": "Pavo cristatus",
            "common_name": "Indian Peafowl",
            "dataset_source": "iNaturalist_Sound",
            "recording_or_obs_id": "100:1",
            "original_observation_url": "https://www.inaturalist.org/observations/100",
            "licence_normalized": "CC-BY",
            "licence_raw": "cc-by",
            "author": "Tester",
            "attribution": "(c) Tester (CC BY)",
            "download_status": "downloaded_valid",
            "local_relative_path": pm.relative_posix(orig_mp3),
            "sha256": orig_sha,
        }
    ]
    man = pm.metadata_dir / "phase3c_audio_manifest.csv"
    with man.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PHASE3B_HEADERS)
        w.writeheader()
        w.writerows(rows)

    # Stub VLC decode check so unit test does not invoke external executable.
    monkeypatch.setattr(
        "src.dataset.phase3d_mp3_conversion._vlc_verify_decodable",
        lambda *args, **kwargs: (True, ""),
    )

    rep = run_phase3d_mp3_conversion(pm.root, vlc_exe=Path("dummy_vlc.exe"))
    assert rep["total_animal_recordings_inspected"] == 1
    assert rep["existing_mp3_preserved_verbatim"] == 1
    assert rep["converted_to_mp3"] == 0
    assert rep["total_validated_mp3"] == 1
    assert rep["policy_audit"]["disallowed_licences"] == 0
    assert rep["policy_audit"]["originals_modified_warnings"] == 0

    out_mp3 = pm.datasets_dir / "audio" / "mp3" / "birds" / "Pavo_cristatus" / "inat_1.mp3"
    assert out_mp3.exists()
    assert compute_sha256(out_mp3) == orig_sha
    assert compute_sha256(orig_mp3) == orig_sha
