"""Leakage-resistant grouped dataset splitting into CSV manifests.

Generates train/validation/test manifests WITHOUT duplicating image files.
All images sharing the same recording, observation, location, or group key
are kept in the same split. Species with insufficient images are explicitly
reported rather than silently dropped.
"""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from src.utils.logging_config import get_logger

logger = get_logger("preprocessing.dataset_splitter")

SPLIT_MANIFEST_HEADERS: list[str] = [
    "image_id",
    "relative_image_path",
    "kingdom",
    "biological_category",
    "species_id",
    "scientific_name",
    "common_name",
    "dataset_source",
    "original_image_id",
    "licence",
    "group_key",
    "group_id",
    "split",
]

DEFAULT_GROUP_PRIORITY: tuple[str, ...] = (
    "collection_or_recording_id",
    "location_id",
    "original_observation_id",
    "dataset_source",
)


@dataclass
class SplitReport:
    """Summary of generated train/validation/test split manifests."""

    kingdom: str
    total_eligible_images: int
    train_count: int
    validation_count: int
    test_count: int
    species_split_counts: dict[str, dict[str, int]]
    insufficient_species: list[dict[str, object]]
    leakage_check_passed: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def resolve_group(
    record: dict[str, str],
    group_priority: Iterable[str] = DEFAULT_GROUP_PRIORITY,
) -> tuple[str, str]:
    """Select the strongest available leakage-prevention group key for a record."""
    for col in group_priority:
        val = (record.get(col) or "").strip()
        if val:
            return col, val
    fallback = (record.get("original_image_id") or record.get("image_id") or "").strip()
    return "image_id", fallback


def split_kingdom_records(
    records: list[dict[str, str]],
    kingdom: str,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    min_images_per_species: int = 10,
    min_train_images_per_species: int = 7,
    group_priority: Iterable[str] = DEFAULT_GROUP_PRIORITY,
) -> tuple[dict[str, list[dict[str, str]]], SplitReport]:
    """Split valid records for one kingdom while preventing group data leakage."""
    ratio_sum = train_ratio + validation_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum:.6f}")

    eligible = [
        r
        for r in records
        if (r.get("kingdom") or "").strip().lower() == kingdom
        and (r.get("validation_status") or "valid").strip().lower() == "valid"
        and (r.get("species_id") or "").strip()
    ]

    by_species: dict[str, list[dict[str, str]]] = defaultdict(list)
    for rec in eligible:
        by_species[rec["species_id"]].append(rec)

    rng = random.Random(random_seed)
    splits: dict[str, list[dict[str, str]]] = {"train": [], "validation": [], "test": []}
    species_counts: dict[str, dict[str, int]] = {}
    insufficient: list[dict[str, object]] = []
    group_to_split: dict[tuple[str, str], str] = {}

    for sp_id in sorted(by_species.keys()):
        sp_records = by_species[sp_id]
        sci_name = sp_records[0].get("scientific_name", sp_id)
        total_sp = len(sp_records)

        if total_sp < min_images_per_species:
            insufficient.append(
                {
                    "species_id": sp_id,
                    "scientific_name": sci_name,
                    "image_count": total_sp,
                    "min_required": min_images_per_species,
                    "reason": "below_min_images_per_species_for_split",
                }
            )

        # Group records strictly so related observations/locations/recordings stay together.
        groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
        for rec in sp_records:
            gk, gv = resolve_group(rec, group_priority)
            groups[(gk, gv)].append(rec)

        group_keys = sorted(groups.keys())
        rng.shuffle(group_keys)

        target_train = total_sp * train_ratio
        target_val = total_sp * validation_ratio
        target_test = total_sp * test_ratio
        counts = {"train": 0, "validation": 0, "test": 0}

        for gkey in group_keys:
            items = groups[gkey]
            # Respect any global assignment of this group across species if applicable.
            if gkey in group_to_split and gkey[0] != "dataset_source":
                chosen = group_to_split[gkey]
            else:
                deficits = {
                    "train": target_train - counts["train"],
                    "validation": target_val - counts["validation"],
                    "test": target_test - counts["test"],
                }
                chosen = max(deficits.items(), key=lambda kv: (kv[1], kv[0] == "train"))[0]
                if gkey[0] != "dataset_source":
                    group_to_split[gkey] = chosen

            for rec in items:
                splits[chosen].append(
                    {
                        "image_id": rec.get("image_id", ""),
                        "relative_image_path": rec.get("relative_image_path", ""),
                        "kingdom": rec.get("kingdom", kingdom),
                        "biological_category": rec.get("biological_category", ""),
                        "species_id": sp_id,
                        "scientific_name": sci_name,
                        "common_name": rec.get("common_name", ""),
                        "dataset_source": rec.get("dataset_source", ""),
                        "original_image_id": rec.get("original_image_id", ""),
                        "licence": rec.get("licence", ""),
                        "group_key": gkey[0],
                        "group_id": gkey[1],
                        "split": chosen,
                    }
                )
            counts[chosen] += len(items)

        species_counts[sp_id] = counts
        if counts["train"] < min_train_images_per_species and total_sp >= min_images_per_species:
            insufficient.append(
                {
                    "species_id": sp_id,
                    "scientific_name": sci_name,
                    "image_count": total_sp,
                    "train_count": counts["train"],
                    "min_train_required": min_train_images_per_species,
                    "reason": "below_min_train_images_after_grouped_split",
                }
            )

    # Verify zero group overlap across splits (excluding coarse dataset_source fallback).
    leakage_ok = True
    seen_groups: dict[tuple[str, str], str] = {}
    for split_name, rows in splits.items():
        for r in rows:
            if r["group_key"] == "dataset_source":
                continue
            key = (r["group_key"], r["group_id"])
            if key in seen_groups and seen_groups[key] != split_name:
                leakage_ok = False
                logger.error("Data leakage detected for group %s across splits!", key)
            seen_groups[key] = split_name

    report = SplitReport(
        kingdom=kingdom,
        total_eligible_images=len(eligible),
        train_count=len(splits["train"]),
        validation_count=len(splits["validation"]),
        test_count=len(splits["test"]),
        species_split_counts=species_counts,
        insufficient_species=insufficient,
        leakage_check_passed=leakage_ok,
    )
    return splits, report


def write_split_manifests(
    splits: dict[str, list[dict[str, str]]],
    output_dir: Path,
    kingdom: str,
) -> dict[str, Path]:
    """Write ``<kingdom>_train.csv``, ``<kingdom>_validation.csv``, ``<kingdom>_test.csv``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for split_name in ("train", "validation", "test"):
        out_path = output_dir / f"{kingdom}_{split_name}.csv"
        with out_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=SPLIT_MANIFEST_HEADERS)
            writer.writeheader()
            for row in splits.get(split_name, []):
                writer.writerow({h: row.get(h, "") for h in SPLIT_MANIFEST_HEADERS})
        written[split_name] = out_path
    return written
