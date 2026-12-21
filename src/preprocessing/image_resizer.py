"""Optional non-destructive image resizing utility (deferred until training prep).

Original downloaded images are NEVER modified or overwritten. Resized copies
are written to a separate output directory (e.g. ``datasets/processed/``).
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image


def resize_image_non_destructive(
    source_path: str | Path,
    output_path: str | Path,
    max_size: tuple[int, int] = (512, 512),
    quality: int = 90,
) -> Path:
    """Create a resized RGB copy of ``source_path`` preserving aspect ratio.

    Raises:
        ValueError: If ``output_path`` resolves to the same path as ``source_path``.
    """
    src = Path(source_path).resolve()
    dst = Path(output_path).resolve()
    if src == dst:
        raise ValueError("Refusing to overwrite original image; provide a separate output_path.")

    dst.parent.mkdir(parents=True, exist_ok=True)
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    with Image.open(src) as img:
        rgb = img.convert("RGB")
        rgb.thumbnail(max_size, resampling)
        save_kwargs = {"quality": quality} if dst.suffix.lower() in {".jpg", ".jpeg", ".webp"} else {}
        rgb.save(dst, **save_kwargs)
    return dst
