"""Animal kingdom training entrypoint (Stage 2: frozen DINOv2 vit_small baseline)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.training.dinov2_baseline import run_dinov2_kingdom_baseline


def run_animal_training(
    root_dir: str | Path | None = None,
    batch_size: int = 16,
    image_size: int = 224,
) -> dict[str, Any]:
    """Run the frozen DINOv2 baseline for the animal kingdom splits."""
    return run_dinov2_kingdom_baseline(
        kingdom="animals",
        root_dir=root_dir,
        batch_size=batch_size,
        image_size=image_size,
    )
