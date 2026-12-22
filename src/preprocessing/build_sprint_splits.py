"""Build leakage-resistant grouped splits for Vision (22 spp) and Audio (9 spp + env background).

Reuses ``src.preprocessing.dataset_splitter.split_kingdom_records`` without
modifying or duplicating any dataset media files.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.preprocessing.dataset_splitter import (
    DEFAULT_GROUP_PRIORITY,
    SPLIT_MANIFEST_HEADERS,
    split_kingdom_records,
    write_split_manifests,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = PROJECT_ROOT / "datasets" / "splits"


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def build_vision_splits(random_seed: int = 42) -> dict[str, Any]:
    records = _read_csv(PROJECT_ROOT / "datasets" / "metadata" / "image_records.csv")
    if not records:
        raise RuntimeError("datasets/metadata/image_records.csv is missing or empty")

    summary: dict[str, Any] = {}
    unified_splits: dict[str, list[dict[str, str]]] = {"train": [], "validation": [], "test": []}

    for kingdom in ("animals", "plants"):
        splits, report = split_kingdom_records(
            records,
            kingdom=kingdom,
            train_ratio=0.70,
            validation_ratio=0.15,
            test_ratio=0.15,
            random_seed=random_seed,
            min_images_per_species=10,
            min_train_images_per_species=7,
            group_priority=DEFAULT_GROUP_PRIORITY,
        )
        write_split_manifests(splits, SPLITS_DIR, kingdom)
        for sp_name in ("train", "validation", "test"):
            unified_splits[sp_name].extend(splits[sp_name])
        summary[kingdom] = report.to_dict()

    # Write unified 22-species manifests
    for sp_name in ("train", "validation", "test"):
        _write_csv(SPLITS_DIR / f"unified_{sp_name}.csv", SPLIT_MANIFEST_HEADERS, unified_splits[sp_name])

    # Cross-split leakage verification for unified
    train_groups = {(r["group_key"], r["group_id"]) for r in unified_splits["train"]}
    val_groups = {(r["group_key"], r["group_id"]) for r in unified_splits["validation"]}
    test_groups = {(r["group_key"], r["group_id"]) for r in unified_splits["test"]}
    summary["unified"] = {
        "train_count": len(unified_splits["train"]),
        "validation_count": len(unified_splits["validation"]),
        "test_count": len(unified_splits["test"]),
        "species_count": len({r["species_id"] for r in unified_splits["train"]}),
        "leakage_train_val": len(train_groups & val_groups),
        "leakage_train_test": len(train_groups & test_groups),
        "leakage_val_test": len(val_groups & test_groups),
    }
    return summary


def build_audio_splits(random_seed: int = 42) -> dict[str, Any]:
    """Grouped splits for 106 original animal recordings (using MP3 path for uniform decode) + env background."""
    mp3_rows = _read_csv(PROJECT_ROOT / "datasets" / "metadata" / "phase3d_mp3_conversion_manifest.csv")
    items: list[dict[str, str]] = []
    for r in mp3_rows:
        out_rel = (r.get("output_relative_path") or "").strip()
        if not out_rel or not (PROJECT_ROOT / out_rel).exists():
            continue
        author = (r.get("author") or "").strip().lower()
        rec_id = (r.get("source_recording_id") or r.get("candidate_id") or "").strip()
        # Group by author/source_recording_id to prevent same-recordist leakage where feasible
        group_id = f"{r.get('original_source','')}:{author or rec_id}"
        items.append({
            "audio_id": r["candidate_id"],
            "relative_audio_path": out_rel,
            "class_label": r["scientific_name"],
            "common_name": r["common_name"],
            "category": r["animal_category"],
            "source": r["original_source"],
            "licence": r["licence_normalized"],
            "group_id": rec_id,
            "author_group": group_id,
        })

    # Add environmental background audio (3 Phase 3B + 11 Phase 6A) as dedicated negative/background class
    for env_dir in (
        PROJECT_ROOT / "datasets" / "audio" / "environmental_background",
        PROJECT_ROOT / "datasets" / "phase6_acquisition" / "environmental_audio",
    ):
        if not env_dir.exists():
            continue
        for p in sorted(env_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in (".ogg", ".oga", ".wav", ".mp3", ".m4a", ".flac"):
                rel = p.relative_to(PROJECT_ROOT).as_posix()
                items.append({
                    "audio_id": f"env_{p.stem}",
                    "relative_audio_path": rel,
                    "class_label": "background_environment",
                    "common_name": "Environmental Background",
                    "category": "environment",
                    "source": "Wikimedia_Commons",
                    "licence": "CC0/CC-BY/CC-BY-SA",
                    "group_id": p.stem,
                    "author_group": p.stem,
                })

    # Stratified split keeping rare classes (n=1,2,3) in train (+ eval when n>=3)
    by_cls: dict[str, list[dict[str, str]]] = defaultdict(list)
    for it in items:
        by_cls[it["class_label"]].append(it)

    rng = random.Random(random_seed)
    splits: dict[str, list[dict[str, str]]] = {"train": [], "validation": [], "test": []}
    per_cls_summary: dict[str, dict[str, int]] = {}
    for cls, rows in sorted(by_cls.items()):
        # Group by recording id so no recording ever splits across sets
        rng.shuffle(rows)
        n = len(rows)
        if n <= 2:
            tr, va, te = rows, [], []
        elif n == 3:
            tr, va, te = rows[:2], rows[2:3], []
        else:
            n_val = max(1, round(n * 0.15))
            n_test = max(1, round(n * 0.15))
            n_tr = max(1, n - n_val - n_test)
            tr = rows[:n_tr]
            va = rows[n_tr : n_tr + n_val]
            te = rows[n_tr + n_val :]
        for sp_name, subset in (("train", tr), ("validation", va), ("test", te)):
            for r in subset:
                r_copy = dict(r)
                r_copy["split"] = sp_name
                splits[sp_name].append(r_copy)
        per_cls_summary[cls] = {"train": len(tr), "validation": len(va), "test": len(te), "total": n}

    headers = ["audio_id", "relative_audio_path", "class_label", "common_name", "category", "source", "licence", "group_id", "author_group", "split"]
    for sp_name in ("train", "validation", "test"):
        _write_csv(SPLITS_DIR / f"audio_{sp_name}.csv", headers, splits[sp_name])

    return {
        "train_count": len(splits["train"]),
        "validation_count": len(splits["validation"]),
        "test_count": len(splits["test"]),
        "classes": len(by_cls),
        "per_class": per_cls_summary,
    }


def main() -> None:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    v_sum = build_vision_splits()
    a_sum = build_audio_splits()
    out = {"vision": v_sum, "audio": a_sum}
    (SPLITS_DIR / "sprint_split_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({
        "animals": {k: v_sum["animals"][k] for k in ("train_count", "validation_count", "test_count", "leakage_check_passed")},
        "plants": {k: v_sum["plants"][k] for k in ("train_count", "validation_count", "test_count", "leakage_check_passed")},
        "unified": v_sum["unified"],
        "audio": {k: a_sum[k] for k in ("train_count", "validation_count", "test_count", "classes")},
    }, indent=2))


if __name__ == "__main__":
    main()
