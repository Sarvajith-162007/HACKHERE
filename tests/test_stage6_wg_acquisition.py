"""Offline unit tests for Stage 6 Western Ghats acquisition & multimodal schema."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from src.dataset.stage6_wg_acquisition import (
    _is_plausible_wg_coord,
    validate_image_file,
)


def test_wg_coordinate_plausibility() -> None:
    assert _is_plausible_wg_coord(11.41, 76.69) is True   # Ooty / Nilgiris
    assert _is_plausible_wg_coord(37.01, -6.48) is False  # Spain WildINTEL
    assert _is_plausible_wg_coord(None, 76.69) is False


def test_validate_image_file_accepts_valid_and_rejects_corrupt(tmp_path: Path) -> None:
    good = tmp_path / "good.jpg"
    Image.new("RGB", (128, 128), color=(40, 120, 60)).save(good)
    ok, w, h, _fmt = validate_image_file(good, min_side=64)
    assert ok is True
    assert (w, h) == (128, 128)

    tiny = tmp_path / "tiny.jpg"
    Image.new("RGB", (32, 32), color=(40, 120, 60)).save(tiny)
    ok_tiny, _, _, msg = validate_image_file(tiny, min_side=64)
    assert ok_tiny is False
    assert "below_min_side" in msg

    bad = tmp_path / "corrupt.jpg"
    bad.write_bytes(b"not an image")
    ok_bad, _, _, msg_bad = validate_image_file(bad)
    assert ok_bad is False
    assert "invalid_image" in msg_bad
