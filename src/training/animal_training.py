"""Train the Animal Kingdom species classifier (18 species, grouped leakage-safe splits)."""

from __future__ import annotations

from pathlib import Path

from src.training.vision_trainer import PROJECT_ROOT, train_vision_model


def main() -> None:
    splits = PROJECT_ROOT / "datasets" / "splits"
    train_vision_model(
        task_name="animals_18_species",
        train_csv=splits / "animals_train.csv",
        val_csv=splits / "animals_validation.csv",
        test_csv=splits / "animals_test.csv",
        final_model_path=PROJECT_ROOT / "models" / "animals" / "final" / "animal_best.pt",
        exp_dir=PROJECT_ROOT / "experiments" / "animals",
        backbone="efficientnet_b0",
        epochs=10,
        batch_size=32,
        lr=3e-4,
    )


if __name__ == "__main__":
    main()
