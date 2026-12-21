"""Offline unit tests for Phase 3 Audio and Text acquisition modules."""

from __future__ import annotations

import wave
from pathlib import Path

from src.dataset.audio_acquisition import (
    _check_biological_observation,
    _is_valid_audio_url,
    detect_audio_format_and_duration,
    probe_xeno_canto_status,
)
from src.dataset.dataset_discovery import MetadataClient
from src.dataset.text_acquisition import _detect_taxonomy_conflicts


def test_detect_audio_format_and_wav_duration(tmp_path: Path) -> None:
    wav_path = tmp_path / "sample.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 8000)  # 0.5 seconds
    ok, fmt, dur, src, _ = detect_audio_format_and_duration(wav_path)
    assert ok is True
    assert fmt == "WAV"
    assert dur == 0.5
    assert src == "stdlib_wave"

    mp3_path = tmp_path / "sample.mp3"
    mp3_path.write_bytes(b"ID3\x03\x00\x00\x00\x00\x00\x00" + b"\x00" * 32)
    ok_m, fmt_m, dur_m, _, _ = detect_audio_format_and_duration(mp3_path)
    assert ok_m is True and fmt_m == "MP3" and dur_m is None

    ogg_path = tmp_path / "sample.ogg"
    ogg_path.write_bytes(b"OggS" + b"\x00" * 40)
    assert detect_audio_format_and_duration(ogg_path)[:2] == (True, "OGG")

    flac_path = tmp_path / "sample.flac"
    flac_path.write_bytes(b"fLaC" + b"\x00" * 40)
    assert detect_audio_format_and_duration(flac_path)[:2] == (True, "FLAC")

    m4a_path = tmp_path / "sample.m4a"
    m4a_path.write_bytes(b"\x00\x00\x00\x20ftypM4A " + b"\x00" * 40)
    assert detect_audio_format_and_duration(m4a_path)[:2] == (True, "M4A")

    html_fake = tmp_path / "error.mp3"
    html_fake.write_bytes(b"<!DOCTYPE html><html>404 Not Found</html>")
    assert detect_audio_format_and_duration(html_fake)[0] is False

    tiny_file = tmp_path / "tiny.wav"
    tiny_file.write_bytes(b"RIFF")
    assert detect_audio_format_and_duration(tiny_file)[0] is False


def test_audio_url_and_environmental_exclusion() -> None:
    assert _is_valid_audio_url("https://static.inaturalist.org/sounds/1.mp3")[0] is True
    assert _is_valid_audio_url("https://example.org/photo.jpg")[0] is False
    assert _is_valid_audio_url("")[0] is False
    assert _check_biological_observation("Background only rain sound", "HUMAN_OBSERVATION") == "environmental_only"
    assert _check_biological_observation("Call of peacock", "PRESERVED_SPECIMEN") == "preserved_specimen"
    assert _check_biological_observation("Male calling at dawn", "HUMAN_OBSERVATION") == "biological_observation"


def test_probe_xeno_canto_reports_auth_required_without_bypassing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("XC_API_KEY", raising=False)

    class _Resp403:
        status_code = 403
        def json(self):
            return {}

    class _Sess:
        def get(self, url, params=None, headers=None, timeout=None):
            return _Resp403()

    client = MetadataClient(cache_dir=tmp_path, min_delay_seconds=0.0, session=_Sess())  # type: ignore[arg-type]
    status = probe_xeno_canto_status(client)
    assert status["status"] == "auth_required_or_unavailable"
    assert status["http_status"] == 403


def test_detect_taxonomy_conflicts_flags_disagreement() -> None:
    rows = [
        {
            "species_id": "sp_x",
            "dataset_source": "GBIF_Backbone",
            "accepted_scientific_name": "Species one",
            "family": "FamilyA",
            "order": "Order1",
            "conflict_flag": "",
        },
        {
            "species_id": "sp_x",
            "dataset_source": "Catalogue_of_Life",
            "accepted_scientific_name": "Species two",
            "family": "FamilyB",
            "order": "Order1",
            "conflict_flag": "",
        },
    ]
    conflicts = _detect_taxonomy_conflicts(rows)
    assert "sp_x" in conflicts
    assert any("accepted_name_mismatch" in msg for msg in conflicts["sp_x"])
    assert any("family_mismatch" in msg for msg in conflicts["sp_x"])
    assert rows[0]["conflict_flag"] != ""
    assert rows[1]["conflict_flag"] != ""
