"""Train the Plant Kingdom species classifier (sprint EfficientNet-B0 + Stage 2 DINOv2 baseline)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.training.dinov2_baseline import run_dinov2_kingdom_baseline
from src.training.vision_trainer import PROJECT_ROOT, train_vision_model


def run_plant_training(
    root_dir: str | Path | None = None,
    batch_size: int = 16,
    image_size: int = 224,
) -> dict[str, Any]:
    """Run the frozen DINOv2 baseline for the plant kingdom splits."""
    return run_dinov2_kingdom_baseline(
        kingdom="plants",
        root_dir=root_dir,
        batch_size=batch_size,
        image_size=image_size,
    )


def main() -> None:
    splits = PROJECT_ROOT / "datasets" / "splits"
    train_vision_model(
        task_name="plants_4_species",
        train_csv=splits / "plants_train.csv",
        val_csv=splits / "plants_validation.csv",
        test_csv=splits / "plants_test.csv",
        final_model_path=PROJECT_ROOT / "models" / "plants" / "final" / "plant_best.pt",
        exp_dir=PROJECT_ROOT / "experiments" / "plants",
        backbone="efficientnet_b0",
        epochs=10,
        batch_size=32,
        lr=3e-4,
    )


if __name__ == "__main__":
    main()
