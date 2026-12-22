"""Train the Plant Kingdom species classifier (4 species, grouped leakage-safe splits)."""

from __future__ import annotations

from pathlib import Path

from src.training.vision_trainer import PROJECT_ROOT, train_vision_model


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
