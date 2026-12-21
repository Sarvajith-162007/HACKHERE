"""Unit tests for ImageValidator, DuplicateDetector, LabelCleaner, and non-destructive resizer."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw
import pytest

from src.preprocessing.duplicate_detector import build_duplicate_report
from src.preprocessing.image_resizer import resize_image_non_destructive
from src.preprocessing.image_validator import ImageValidator
from src.preprocessing.label_cleaner import audit_labels


def test_validator_detects_valid_corrupt_empty_small_and_extension(tmp_path: Path) -> None:
    validator = ImageValidator(min_width=64, min_height=64)

    valid_img = tmp_path / "valid.jpg"
    Image.new("RGB", (128, 96), color=(10, 120, 40)).save(valid_img, format="JPEG")
    res_valid = validator.validate_file(valid_img)
    assert res_valid.is_valid is True
    assert res_valid.status == "valid"
    assert (res_valid.width, res_valid.height) == (128, 96)
    assert len(res_valid.sha256) == 64
    assert len(res_valid.dhash) == 16

    corrupt_img = tmp_path / "corrupt.jpg"
    corrupt_img.write_bytes(b"not a real jpeg image payload")
    res_corrupt = validator.validate_file(corrupt_img)
    assert res_corrupt.is_valid is False
    assert res_corrupt.status == "corrupt"
    # Invalid files must NOT be silently deleted.
    assert corrupt_img.exists()

    empty_img = tmp_path / "empty.jpg"
    empty_img.write_bytes(b"")
    assert validator.validate_file(empty_img).status == "empty_file"

    tiny_img = tmp_path / "tiny.png"
    Image.new("RGB", (32, 32), color=(255, 0, 0)).save(tiny_img, format="PNG")
    assert validator.validate_file(tiny_img).status == "too_small"

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("hello", encoding="utf-8")
    assert validator.validate_file(bad_ext).status == "invalid_extension"

    missing = tmp_path / "does_not_exist.jpg"
    assert validator.validate_file(missing).status == "missing"


def test_duplicate_detector_finds_exact_and_near_duplicates(tmp_path: Path) -> None:
    validator = ImageValidator(min_width=64, min_height=64)

    img_a = tmp_path / "a.png"
    base = Image.new("RGB", (128, 128), color=(20, 40, 60))
    draw = ImageDraw.Draw(base)
    draw.rectangle([16, 16, 96, 96], fill=(220, 200, 30))
    base.save(img_a, format="PNG")

    # Exact byte copy.
    img_b = tmp_path / "b.png"
    img_b.write_bytes(img_a.read_bytes())

    # Near duplicate (saved as JPEG with slightly altered brightness / quality).
    img_c = tmp_path / "c.jpg"
    base.save(img_c, format="JPEG", quality=75)

    # Distinct image.
    img_d = tmp_path / "d.png"
    distinct = Image.new("RGB", (128, 128), color=(240, 240, 240))
    ddraw = ImageDraw.Draw(distinct)
    ddraw.ellipse([40, 10, 120, 120], fill=(10, 10, 10))
    distinct.save(img_d, format="PNG")

    records = []
    for idx, p in enumerate((img_a, img_b, img_c, img_d)):
        val = validator.validate_file(p)
        records.append(
            {
                "image_id": f"img_{idx}",
                "relative_image_path": p.name,
                "species_id": "pavo_cristatus",
                "sha256": val.sha256,
                "dhash": val.dhash,
            }
        )

    dup = build_duplicate_report(records, hamming_threshold=4)
    assert len(dup.exact_duplicate_groups) == 1
    assert len(dup.exact_duplicate_groups[0]) == 2
    assert len(dup.near_duplicate_pairs) >= 1


def test_label_cleaner_reports_missing_and_invalid_taxonomy() -> None:
    report = audit_labels(
        [
            {"image_id": "1", "scientific_name": "Pavo cristatus", "kingdom": "animals", "biological_category": "birds"},
            {"image_id": "2", "scientific_name": "", "kingdom": "animals", "biological_category": "birds"},
            {"image_id": "3", "scientific_name": "Unknown sp.", "kingdom": "plants", "biological_category": "flowers"},
        ]
    )
    assert report.total_records == 3
    assert report.valid_records == 1
    assert report.missing_label_count == 1
    assert report.invalid_taxonomy_count == 1
    assert report.class_distribution_by_kingdom["animals"] == {"Pavo cristatus": 1}


def test_non_destructive_resizer_refuses_overwrite(tmp_path: Path) -> None:
    src = tmp_path / "orig.png"
    dst = tmp_path / "resized.jpg"
    Image.new("RGB", (400, 200), color=(80, 120, 200)).save(src, format="PNG")

    with pytest.raises(ValueError, match="Refusing to overwrite"):
        resize_image_non_destructive(src, src)

    out = resize_image_non_destructive(src, dst, max_size=(200, 200))
    assert out.exists()
    with Image.open(src) as orig_im, Image.open(out) as new_im:
        assert orig_im.size == (400, 200)
        assert new_im.size == (200, 100)
