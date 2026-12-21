"""Image integrity, format, dimension, and hash validation utilities.

Never deletes, modifies, or silently discards invalid files.
Every inspected image receives an explicit ``validation_status`` and note.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, UnidentifiedImageError

from src.utils.logging_config import get_logger

logger = get_logger("preprocessing.image_validator")

DEFAULT_ALLOWED_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
)
DEFAULT_ALLOWED_FORMATS: frozenset[str] = frozenset(
    {"JPEG", "PNG", "WEBP", "BMP", "TIFF"}
)


@dataclass(frozen=True)
class ValidationResult:
    """Structured validation outcome for a single image file."""

    path: str
    is_valid: bool
    status: str  # "valid", "missing", "empty_file", "too_large", "invalid_extension", "invalid_format", "corrupt", "too_small"
    image_format: str = ""
    width: int | None = None
    height: int | None = None
    file_size_bytes: int = 0
    sha256: str = ""
    dhash: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest incrementally (low memory footprint)."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (dHash) using Pillow only.

    Returns a 16-character hexadecimal string for ``hash_size=8``.
    """
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    gray = img.convert("L").resize((hash_size + 1, hash_size), resampling)
    pixels = list(gray.tobytes())
    bits = 0
    for row in range(hash_size):
        row_offset = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | (1 if pixels[row_offset + col] > pixels[row_offset + col + 1] else 0)
    hex_len = (hash_size * hash_size) // 4
    return f"{bits:0{hex_len}x}"


def load_image_rgb(file_path: str | Path) -> Image.Image:
    """Consistent RGB image loader for downstream preprocessing and training."""
    with Image.open(file_path) as img:
        return img.convert("RGB")


class ImageValidator:
    """Validates image files non-destructively and records integrity metadata."""

    def __init__(
        self,
        allowed_extensions: Iterable[str] = DEFAULT_ALLOWED_EXTENSIONS,
        allowed_formats: Iterable[str] = DEFAULT_ALLOWED_FORMATS,
        min_width: int = 64,
        min_height: int = 64,
        max_file_size_mb: float = 50.0,
        should_compute_sha256: bool = True,
        should_compute_dhash: bool = True,
    ) -> None:
        self.allowed_extensions = {ext.lower() for ext in allowed_extensions}
        self.allowed_formats = {fmt.upper() for fmt in allowed_formats}
        self.min_width = min_width
        self.min_height = min_height
        self.max_file_size_bytes = int(max_file_size_mb * 1024 * 1024)
        self.should_compute_sha256 = should_compute_sha256
        self.should_compute_dhash = should_compute_dhash

    def validate_file(self, file_path: str | Path) -> ValidationResult:
        """Validate a single image file without modifying or deleting it."""
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            return ValidationResult(
                path=str(path),
                is_valid=False,
                status="missing",
                notes="File does not exist or is not a regular file.",
            )

        size = path.stat().st_size
        if size == 0:
            return ValidationResult(
                path=str(path),
                is_valid=False,
                status="empty_file",
                file_size_bytes=0,
                notes="File is 0 bytes.",
            )

        if size > self.max_file_size_bytes:
            return ValidationResult(
                path=str(path),
                is_valid=False,
                status="too_large",
                file_size_bytes=size,
                notes=f"File size ({size} bytes) exceeds limit ({self.max_file_size_bytes} bytes).",
            )

        if path.suffix.lower() not in self.allowed_extensions:
            return ValidationResult(
                path=str(path),
                is_valid=False,
                status="invalid_extension",
                file_size_bytes=size,
                notes=f"Extension {path.suffix!r} is not in allowed extensions.",
            )

        sha256 = compute_sha256(path) if self.should_compute_sha256 else ""

        try:
            # verify() checks header/structure; reopen to force pixel decode.
            with Image.open(path) as probe:
                fmt = (probe.format or "").upper()
                probe.verify()

            with Image.open(path) as img:
                img.load()
                width, height = img.size
                dhash = compute_dhash(img) if self.should_compute_dhash else ""
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            return ValidationResult(
                path=str(path),
                is_valid=False,
                status="corrupt",
                file_size_bytes=size,
                sha256=sha256,
                notes=f"Corrupt or unreadable image: {type(exc).__name__}: {exc}",
            )

        if fmt not in self.allowed_formats:
            return ValidationResult(
                path=str(path),
                is_valid=False,
                status="invalid_format",
                image_format=fmt,
                width=width,
                height=height,
                file_size_bytes=size,
                sha256=sha256,
                dhash=dhash,
                notes=f"Image format {fmt!r} is not in allowed formats {sorted(self.allowed_formats)}.",
            )

        if width < self.min_width or height < self.min_height:
            return ValidationResult(
                path=str(path),
                is_valid=False,
                status="too_small",
                image_format=fmt,
                width=width,
                height=height,
                file_size_bytes=size,
                sha256=sha256,
                dhash=dhash,
                notes=f"Dimensions {width}x{height} below minimum {self.min_width}x{self.min_height}.",
            )

        return ValidationResult(
            path=str(path),
            is_valid=True,
            status="valid",
            image_format=fmt,
            width=width,
            height=height,
            file_size_bytes=size,
            sha256=sha256,
            dhash=dhash,
            notes="ok",
        )

    def validate_batch(self, file_paths: Iterable[str | Path]) -> list[ValidationResult]:
        """Validate a sequence of image paths incrementally."""
        results = [self.validate_file(p) for p in file_paths]
        valid = sum(1 for r in results if r.is_valid)
        logger.info("Validated %d images: valid=%d, invalid=%d", len(results), valid, len(results) - valid)
        return results
