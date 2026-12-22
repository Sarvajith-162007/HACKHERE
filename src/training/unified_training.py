"""Train the unified 22-species biodiversity vision classifier with open-set unknown rejection."""

from __future__ import annotations

from src.training.vision_trainer import PROJECT_ROOT, train_vision_model


def main() -> None:
    splits = PROJECT_ROOT / "datasets" / "splits"
    train_vision_model(
        task_name="unified_22_biodiversity",
        train_csv=splits / "unified_train.csv",
        val_csv=splits / "unified_validation.csv",
        test_csv=splits / "unified_test.csv",
        final_model_path=PROJECT_ROOT / "models" / "unified" / "biodiversity_22_best.pt",
        exp_dir=PROJECT_ROOT / "experiments" / "unified",
        backbone="efficientnet_b0",
        epochs=10,
        batch_size=32,
        lr=3e-4,
        eval_open_set=True,
    )


if __name__ == "__main__":
    main()
