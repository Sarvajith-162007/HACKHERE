"""Run the complete hackathon sprint training pipeline on GPU (RTX 5050)."""

from __future__ import annotations

import json
import time
from pathlib import Path

from src.training.animal_training import main as train_animals
from src.training.audio_training import train_audio_model
from src.training.plant_training import main as train_plants
from src.training.unified_training import main as train_unified

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    t0 = time.time()
    print("=== SPRINT TRAINING 1/4: UNIFIED 22-SPECIES VISION ===", flush=True)
    train_unified()
    print("\n=== SPRINT TRAINING 2/4: ANIMALS 18-SPECIES VISION ===", flush=True)
    train_animals()
    print("\n=== SPRINT TRAINING 3/4: PLANTS 4-SPECIES VISION ===", flush=True)
    train_plants()
    print("\n=== SPRINT TRAINING 4/4: BIOACOUSTIC AUDIO 10-CLASS CNN ===", flush=True)
    train_audio_model(epochs=35, lr=1e-3)

    summary = {}
    for name in ("unified", "animals", "plants", "audio"):
        mp = ROOT / "experiments" / name / "metrics.json"
        if mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))
            summary[name] = {
                "backbone": m["backbone"],
                "train_seconds": m["train_seconds"],
                "best_val_acc": m["best_val_acc"],
                "test_top1": m["test_metrics"]["top1_accuracy"],
                "test_top3": m["test_metrics"]["top3_accuracy"],
                "test_macro_f1": m["test_metrics"]["macro_f1"],
                "open_set_auroc": m.get("open_set_unknown_rejection", {}).get("auroc_known_vs_unknown"),
            }
    out = ROOT / "experiments" / "sprint_training_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== ALL 4 MODELS TRAINED & EVALUATED in {round(time.time()-t0, 1)}s ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
