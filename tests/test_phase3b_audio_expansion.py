"""Offline unit tests for Phase 3B audio validation upgrades and expansion helpers."""

from __future__ import annotations

import struct
from pathlib import Path

from src.dataset.audio_acquisition import detect_audio_format_and_duration
from src.dataset.phase3b_audio_expansion import (
    ANIMAL_SHORTLIST,
    PLANT_SHORTLIST,
    infer_call_type_hint,
    infer_season_hint,
)


def _write_ieee_float_wav(path: Path, sample_rate: int = 16000, channels: int = 1, duration_sec: float = 0.5) -> None:
    bps = 32
    byte_rate = sample_rate * channels * (bps // 8)
    block_align = channels * (bps // 8)
    num_frames = int(sample_rate * duration_sec)
    data_bytes = b"\x00" * (num_frames * block_align)
    fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, channels, sample_rate, byte_rate, block_align, bps)
    data_chunk = struct.pack("<4sI", b"data", len(data_bytes)) + data_bytes
    riff = struct.pack("<4sI4s", b"RIFF", 4 + len(fmt_chunk) + len(data_chunk), b"WAVE")
    path.write_bytes(riff + fmt_chunk + data_chunk)


def _write_flac_streaminfo(path: Path, sample_rate: int = 44100, total_samples: int = 88200) -> None:
    # Build minimal 34-byte STREAMINFO block (2.0s at 44.1 kHz).
    prefix = b"\x00" * 10
    packed = (sample_rate << 44) | (0 << 41) | (15 << 36) | total_samples
    mid = packed.to_bytes(8, "big")
    md5 = b"\x00" * 16
    streaminfo = prefix + mid + md5
    blk_hdr = bytes([0x80]) + len(streaminfo).to_bytes(3, "big")
    path.write_bytes(b"fLaC" + blk_hdr + streaminfo)


def _write_m4a_mvhd(path: Path, timescale: int = 1000, duration: int = 12500) -> None:
    ftyp = struct.pack(">I4s4sI", 16, b"ftyp", b"M4A ", 0)
    mvhd_payload = struct.pack(">BBBBIII", 0, 0, 0, 0, 0, 0, timescale) + struct.pack(">I", duration) + b"\x00" * 12
    mvhd = struct.pack(">I4s", 8 + len(mvhd_payload), b"mvhd") + mvhd_payload
    moov = struct.pack(">I4s", 8 + len(mvhd), b"moov") + mvhd
    path.write_bytes(ftyp + moov)


def test_stdlib_validator_handles_ieee_float_wav_flac_and_m4a(tmp_path: Path) -> None:
    fwav = tmp_path / "float.wav"
    _write_ieee_float_wav(fwav, sample_rate=16000, duration_sec=0.5)
    ok, fmt, dur, src, notes = detect_audio_format_and_duration(fwav)
    assert ok is True
    assert fmt == "WAV"
    assert dur == 0.5
    assert src == "stdlib_riff"
    assert "IEEE_FLOAT" in notes

    flac = tmp_path / "clip.flac"
    _write_flac_streaminfo(flac, sample_rate=44100, total_samples=88200)
    ok_f, fmt_f, dur_f, src_f, _ = detect_audio_format_and_duration(flac)
    assert ok_f is True
    assert fmt_f == "FLAC"
    assert dur_f == 2.0
    assert src_f == "stdlib_flac_streaminfo"

    m4a = tmp_path / "clip.m4a"
    _write_m4a_mvhd(m4a, timescale=1000, duration=12500)
    ok_m, fmt_m, dur_m, src_m, _ = detect_audio_format_and_duration(m4a)
    assert ok_m is True
    assert fmt_m == "M4A"
    assert dur_m == 12.5
    assert src_m == "stdlib_mp4_mvhd"


def test_season_and_call_type_inference() -> None:
    assert infer_season_hint("2025-07-14") == "monsoon_JJAS"
    assert infer_season_hint("2025-01-03") == "winter_DJF"
    assert infer_season_hint("2025-04-20") == "pre_monsoon_MAM"
    assert infer_season_hint("2025-10-10") == "post_monsoon_ON"
    assert infer_season_hint("") == "unknown"

    assert infer_call_type_hint("Male alarm call at dawn") == "alarm;call"
    assert infer_call_type_hint("Chorus of frogs") == "chorus"
    assert infer_call_type_hint("") == "unspecified"


def test_animal_shortlist_exact_18_species() -> None:
    assert len(ANIMAL_SHORTLIST) == 18
    assert len(PLANT_SHORTLIST) == 4
    assert all(s["kingdom"] == "animals" for s in ANIMAL_SHORTLIST)
