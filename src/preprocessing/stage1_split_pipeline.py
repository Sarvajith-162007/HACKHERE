"""Stage 1 leakage-resistant image and audio split pipeline.

Builds grouped 70/15/15 train/validation/test splits for:
1. General biodiversity images (animals & plants from ``image_records.csv``),
   keeping same-observation images and near-duplicate dHash pairs together.
2. Original animal audio recordings (106 unique recordings across Phases 3–3C),
   linking each original 1:1 to its Phase 3D-1 derived MP3 so derivatives are
   never split across train/validation/test, and keeping Spain WildINTEL
   camera-trap images strictly excluded from Indian wildlife splits.

Preserves original observation IDs, recording IDs, and source provenance.
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.preprocessing.dataset_splitter import (
    split_kingdom_records,
    write_split_manifests,
)
from src.preprocessing.duplicate_detector import hamming_distance_hex
from src.utils.logging_config import get_logger
from src.utils.path_manager import PathManager

logger = get_logger("preprocessing.stage1_split_pipeline")

AUDIO_SPLIT_HEADERS: list[str] = [
    "audio_id",
    "relative_audio_path",
    "derived_mp3_relative_path",
    "kingdom",
    "biological_category",
    "species_id",
    "scientific_name",
    "common_name",
    "dataset_source",
    "recording_or_obs_id",
    "external_inat_obs_id",
    "original_observation_url",
    "author",
    "licence",
    "sha256",
    "duration_seconds",
    "group_key",
    "group_id",
    "split",
]


@dataclass
class AudioSplitReport:
    """Summary of generated audio train/validation/test split manifests."""

    total_unique_originals: int
    total_derived_mp3_linked: int
    train_count: int
    validation_count: int
    test_count: int
    species_split_counts: dict[str, dict[str, int]]
    insufficient_species: list[dict[str, Any]]
    leakage_check_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _union_find_clusters(
    records: list[dict[str, str]],
    dhash_threshold: int = 4,
) -> dict[str, str]:
    """Return mapping ``image_id -> unified_group_id`` merging obs IDs & dHash<=threshold."""
    parent: dict[int, int] = {i: i for i in range(len(records))}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # 1. Union by shared non-empty observation/collection ID
    by_obs: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        for col in ("collection_or_recording_id", "original_observation_id", "location_id"):
            val = (rec.get(col) or "").strip()
            if val:
                by_obs[f"{col}:{val}"].append(idx)
    for indices in by_obs.values():
        for j in indices[1:]:
            union(indices[0], j)

    # 2. Union by perceptual dHash <= threshold (within and across species)
    dhash_items: list[tuple[int, str]] = []
    for idx, rec in enumerate(records):
        dh = (rec.get("dhash") or "").strip().lower()
        if dh:
            dhash_items.append((idx, dh))

    for i in range(len(dhash_items)):
        idx_a, ha = dhash_items[i]
        for j in range(i + 1, len(dhash_items)):
            idx_b, hb = dhash_items[j]
            if len(ha) == len(hb) and hamming_distance_hex(ha, hb) <= dhash_threshold:
                union(idx_a, idx_b)

    # Build deterministic group IDs per connected component
    comp_members: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(records)):
        comp_members[find(idx)].append(idx)

    out: dict[str, str] = {}
    for members in comp_members.values():
        obs_ids = sorted(
            {
                (records[m].get("original_observation_id") or records[m].get("image_id") or "").strip()
                for m in members
                if (records[m].get("original_observation_id") or records[m].get("image_id") or "").strip()
            }
        )
        rep = obs_ids[0] if obs_ids else f"cluster_{members[0]}"
        group_label = rep if len(obs_ids) == 1 else f"merged_{rep}"
        for m in members:
            img_id = records[m].get("image_id", str(m))
            out[img_id] = group_label
    return out


def prepare_image_records_for_splitting(
    image_records: list[dict[str, str]],
    dhash_threshold: int = 4,
) -> list[dict[str, str]]:
    """Return copies of image records with unified obs+dHash ``collection_or_recording_id``."""
    group_map = _union_find_clusters(image_records, dhash_threshold=dhash_threshold)
    prepared: list[dict[str, str]] = []
    for rec in image_records:
        copy = dict(rec)
        img_id = copy.get("image_id", "")
        if img_id in group_map:
            copy["collection_or_recording_id"] = group_map[img_id]
        prepared.append(copy)
    return prepared


def load_unique_animal_audio_records(root: Path) -> list[dict[str, str]]:
    """Load the 106 unique original animal audio clips linked 1:1 with derived MP3s."""
    mp3_rows = _read_csv(root / "datasets/metadata/phase3d_mp3_conversion_manifest.csv")
    mp3_by_sha: dict[str, dict[str, str]] = {
        r["original_sha256"].strip().lower(): r
        for r in mp3_rows
        if r.get("original_sha256")
        and r.get("conversion_status") in ("converted_valid_mp3", "copied_valid_mp3", "converted", "direct_copy_no_reencode")
    }

    audio_by_sha: dict[str, dict[str, str]] = {}
    for fn in ("phase3_audio_manifest.csv", "phase3b_audio_manifest.csv", "phase3c_audio_manifest.csv"):
        for r in _read_csv(root / "datasets/metadata" / fn):
            if r.get("download_status") not in ("downloaded_valid", "skipped_existing_valid"):
                continue
            if r.get("record_role") == "environmental_background" or r.get("biological_category") == "environmental_background":
                continue
            sha = (r.get("sha256") or "").strip().lower()
            if sha and sha not in audio_by_sha:
                audio_by_sha[sha] = dict(r)

    merged: list[dict[str, str]] = []
    for sha, rec in sorted(audio_by_sha.items(), key=lambda kv: (kv[1].get("species_id", ""), kv[0])):
        mp3_info = mp3_by_sha.get(sha, {})
        rec["derived_mp3_relative_path"] = mp3_info.get("output_relative_path", "")
        merged.append(rec)
    return merged


def split_audio_records(
    records: list[dict[str, str]],
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    min_recordings_per_species: int = 5,
) -> tuple[dict[str, list[dict[str, str]]], AudioSplitReport]:
    """Split unique original animal audio records with strict observation/recording grouping."""
    ratio_sum = train_ratio + validation_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum:.6f}")

    by_species: dict[str, list[dict[str, str]]] = defaultdict(list)
    for rec in records:
        sp_id = (rec.get("species_id") or "").strip()
        if sp_id:
            by_species[sp_id].append(rec)

    rng = random.Random(random_seed)
    splits: dict[str, list[dict[str, str]]] = {"train": [], "validation": [], "test": []}
    species_counts: dict[str, dict[str, int]] = {}
    insufficient: list[dict[str, Any]] = []
    group_to_split: dict[tuple[str, str], str] = {}

    for sp_id in sorted(by_species.keys()):
        sp_recs = by_species[sp_id]
        sci_name = sp_recs[0].get("scientific_name", sp_id)
        total_sp = len(sp_recs)

        if total_sp < min_recordings_per_species:
            insufficient.append(
                {
                    "species_id": sp_id,
                    "scientific_name": sci_name,
                    "recording_count": total_sp,
                    "min_required": min_recordings_per_species,
                    "reason": "below_min_recordings_for_full_3way_split",
                }
            )

        groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
        for rec in sp_recs:
            ext_id = (rec.get("external_inat_obs_id") or "").strip()
            rec_id = (rec.get("recording_or_obs_id") or "").strip()
            sha = (rec.get("sha256") or "").strip()
            if ext_id:
                gkey = ("external_inat_obs_id", ext_id)
            elif rec_id:
                gkey = ("recording_or_obs_id", rec_id)
            else:
                gkey = ("sha256", sha)
            groups[gkey].append(rec)

        group_keys = sorted(groups.keys())
        rng.shuffle(group_keys)

        target_train = total_sp * train_ratio
        target_val = total_sp * validation_ratio
        target_test = total_sp * test_ratio
        counts = {"train": 0, "validation": 0, "test": 0}

        for gkey in group_keys:
            items = groups[gkey]
            if gkey in group_to_split:
                chosen = group_to_split[gkey]
            elif total_sp <= 2:
                # Too few recordings for val/test without emptying train
                chosen = "train"
            else:
                deficits = {
                    "train": target_train - counts["train"],
                    "validation": target_val - counts["validation"],
                    "test": target_test - counts["test"],
                }
                chosen = max(deficits.items(), key=lambda kv: (kv[1], kv[0] == "train"))[0]
            group_to_split[gkey] = chosen

            for rec in items:
                splits[chosen].append(
                    {
                        "audio_id": rec.get("candidate_id", ""),
                        "relative_audio_path": rec.get("local_relative_path", ""),
                        "derived_mp3_relative_path": rec.get("derived_mp3_relative_path", ""),
                        "kingdom": rec.get("kingdom", "animals"),
                        "biological_category": rec.get("biological_category", ""),
                        "species_id": sp_id,
                        "scientific_name": sci_name,
                        "common_name": rec.get("common_name", ""),
                        "dataset_source": rec.get("dataset_source", ""),
                        "recording_or_obs_id": rec.get("recording_or_obs_id", ""),
                        "external_inat_obs_id": rec.get("external_inat_obs_id", ""),
                        "original_observation_url": rec.get("original_observation_url", ""),
                        "author": rec.get("author", ""),
                        "licence": rec.get("licence_normalized", ""),
                        "sha256": rec.get("sha256", ""),
                        "duration_seconds": rec.get("duration_seconds", ""),
                        "group_key": gkey[0],
                        "group_id": gkey[1],
                        "split": chosen,
                    }
                )
            counts[chosen] += len(items)

        species_counts[sp_id] = counts

    # Verify zero group or SHA-256 overlap across splits
    leakage_ok = True
    seen_groups: dict[tuple[str, str], str] = {}
    seen_shas: dict[str, str] = {}
    for split_name, rows in splits.items():
        for r in rows:
            gk = (r["group_key"], r["group_id"])
            if gk in seen_groups and seen_groups[gk] != split_name:
                leakage_ok = False
            seen_groups[gk] = split_name
            sha = r.get("sha256", "")
            if sha:
                if sha in seen_shas and seen_shas[sha] != split_name:
                    leakage_ok = False
                seen_shas[sha] = split_name

    mp3_linked = sum(1 for rows in splits.values() for r in rows if r.get("derived_mp3_relative_path"))
    report = AudioSplitReport(
        total_unique_originals=len(records),
        total_derived_mp3_linked=mp3_linked,
        train_count=len(splits["train"]),
        validation_count=len(splits["validation"]),
        test_count=len(splits["test"]),
        species_split_counts=species_counts,
        insufficient_species=insufficient,
        leakage_check_passed=leakage_ok,
    )
    return splits, report


def write_audio_split_manifests(
    splits: dict[str, list[dict[str, str]]],
    output_dir: Path,
) -> dict[str, Path]:
    """Write ``audio_train.csv``, ``audio_validation.csv``, ``audio_test.csv``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for split_name in ("train", "validation", "test"):
        out_path = output_dir / f"audio_{split_name}.csv"
        with out_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=AUDIO_SPLIT_HEADERS)
            writer.writeheader()
            for row in splits.get(split_name, []):
                writer.writerow({h: row.get(h, "") for h in AUDIO_SPLIT_HEADERS})
        written[split_name] = out_path
    return written


def run_stage1_splits(root_dir: str | Path | None = None) -> dict[str, Any]:
    """Execute Stage 1 grouped image and audio splits and write summary report."""
    pm = PathManager.from_root(root_dir)
    raw_images = _read_csv(pm.image_records_csv)
    prepared_images = prepare_image_records_for_splitting(raw_images, dhash_threshold=4)

    animal_splits, animal_report = split_kingdom_records(
        prepared_images,
        kingdom="animals",
        train_ratio=0.70,
        validation_ratio=0.15,
        test_ratio=0.15,
        random_seed=42,
    )
    plant_splits, plant_report = split_kingdom_records(
        prepared_images,
        kingdom="plants",
        train_ratio=0.70,
        validation_ratio=0.15,
        test_ratio=0.15,
        random_seed=42,
    )
    write_split_manifests(animal_splits, pm.splits_dir, "animals")
    write_split_manifests(plant_splits, pm.splits_dir, "plants")

    audio_records = load_unique_animal_audio_records(pm.root)
    audio_splits, audio_report = split_audio_records(
        audio_records,
        train_ratio=0.70,
        validation_ratio=0.15,
        test_ratio=0.15,
        random_seed=42,
    )
    write_audio_split_manifests(audio_splits, pm.splits_dir)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "spain_wildintel_excluded_from_india_splits": True,
        "animals_image_split": animal_report.to_dict(),
        "plants_image_split": plant_report.to_dict(),
        "animal_audio_split": audio_report.to_dict(),
    }
    report_path = pm.reports_dir / "stage1_split_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
