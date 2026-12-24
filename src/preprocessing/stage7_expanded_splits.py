"""Stage 7: Leakage-safe expanded audio splitting & M4A/AAC->MP3 preparation.

Preserves Stage 1–6 artifacts and Stage 1's held-out test set completely unchanged.
Writes new manifests under ``datasets/phase7/splits/`` and converts Stage 6
non-soundfile formats (M4A/AAC) into ``datasets/phase7/audio_mp3/`` while keeping
every original and its derived MP3 in the exact same split.
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.dataset.phase3d_mp3_conversion import (
    ENCODING_BITRATE_KBPS,
    ENCODING_SAMPLE_RATE,
    _vlc_convert_to_mp3,
    find_vlc_executable,
)
from src.preprocessing.stage1_split_pipeline import AUDIO_SPLIT_HEADERS
from src.utils.path_manager import PathManager


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _ensure_stage7_mp3(pm: PathManager, row: dict[str, str], vlc_exe: Path | None) -> str:
    """Return a BirdNET/soundfile-compatible relative path (copying .mpga or converting M4A/AAC)."""
    import shutil

    fmt = (row.get("audio_format") or "").upper()
    rel = row["audio_relative_path"]
    orig_path = pm.root / rel
    if fmt in ("WAV", "MP3", "FLAC", "OGG") and orig_path.suffix.lower() in (".wav", ".mp3", ".flac", ".ogg"):
        return rel
    mp3_dir = pm.datasets_dir / "phase7" / "audio_mp3" / row["species_id"]
    mp3_dir.mkdir(parents=True, exist_ok=True)
    dest = mp3_dir / f"{orig_path.stem}.mp3"
    if not dest.exists():
        if fmt == "MP3":
            shutil.copy2(orig_path, dest)
        else:
            if vlc_exe is None:
                raise RuntimeError("VLC executable not found for M4A/AAC conversion.")
            ok, err = _vlc_convert_to_mp3(
                vlc_exe, orig_path, dest, bitrate_kbps=ENCODING_BITRATE_KBPS, sample_rate=ENCODING_SAMPLE_RATE
            )
            if not ok:
                raise RuntimeError(f"Failed converting {orig_path}: {err}")
    return pm.relative_posix(dest)


def run_stage7_expanded_splits(
    root_dir: str | Path | None = None,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Create leakage-safe expanded audio splits under ``datasets/phase7/splits/``."""
    pm = PathManager.from_root(root_dir)
    p7_splits_dir = pm.datasets_dir / "phase7" / "splits"
    p7_splits_dir.mkdir(parents=True, exist_ok=True)

    splits: dict[str, list[dict[str, str]]] = {"train": [], "validation": [], "test": []}
    stage1_species_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "validation": 0, "test": 0})

    # 1. Preserve all 106 Stage 1 audio assignments verbatim
    for split_name in ("train", "validation", "test"):
        for r in _read_csv(pm.splits_dir / f"audio_{split_name}.csv"):
            splits[split_name].append(dict(r))
            stage1_species_counts[r["species_id"]][split_name] += 1

    # 2. Load Stage 6 Western Ghats observations
    p6_rows = _read_csv(pm.datasets_dir / "phase6" / "multimodal_observations.csv")
    vlc_exe = find_vlc_executable()

    by_species: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in p6_rows:
        by_species[r["species_id"]].append(r)

    rng = random.Random(random_seed)
    insufficient_species: list[dict[str, Any]] = []
    expanded_species_counts: dict[str, dict[str, int]] = {
        sp: dict(cnts) for sp, cnts in stage1_species_counts.items()
    }

    # Preserve insufficient flags for Stage 1 low-sample species
    for sp, cnts in stage1_species_counts.items():
        tot = sum(cnts.values())
        if tot < 5:
            insufficient_species.append(
                {
                    "species_id": sp,
                    "total_recordings": tot,
                    "min_required": 5,
                    "reason": "below_min_recordings_for_3way_eval",
                }
            )

    for sp_id in sorted(by_species.keys()):
        sp_rows = by_species[sp_id]
        total_sp = len(sp_rows) + sum(stage1_species_counts[sp_id].values())
        cnts = expanded_species_counts.setdefault(sp_id, {"train": 0, "validation": 0, "test": 0})

        if total_sp < 5:
            insufficient_species.append(
                {
                    "species_id": sp_id,
                    "total_recordings": total_sp,
                    "min_required": 5,
                    "reason": "below_min_recordings_for_3way_eval",
                }
            )

        # Group by source_observation_id
        groups: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in sp_rows:
            groups[r["source_observation_id"]].append(r)
        gkeys = sorted(groups.keys())
        rng.shuffle(gkeys)

        for idx, gk in enumerate(gkeys):
            if total_sp < 5:
                chosen = "train"
            else:
                # Ensure >=1 val and >=1 test, ~70/15/15
                if cnts["validation"] == 0 and idx >= 1:
                    chosen = "validation"
                elif cnts["test"] == 0 and idx >= 2:
                    chosen = "test"
                else:
                    deficits = {
                        "train": total_sp * 0.70 - cnts["train"],
                        "validation": total_sp * 0.15 - cnts["validation"],
                        "test": total_sp * 0.15 - cnts["test"],
                    }
                    chosen = max(deficits.items(), key=lambda kv: (kv[1], kv[0] == "train"))[0]

            for r in groups[gk]:
                mp3_rel = _ensure_stage7_mp3(pm, r, vlc_exe)
                splits[chosen].append(
                    {
                        "audio_id": r["observation_key"],
                        "relative_audio_path": r["audio_relative_path"],
                        "derived_mp3_relative_path": mp3_rel,
                        "kingdom": "animals",
                        "biological_category": r.get("iconic_taxon", "animals").lower(),
                        "species_id": sp_id,
                        "scientific_name": r["scientific_name"],
                        "common_name": r.get("common_name", ""),
                        "dataset_source": r["dataset_source"],
                        "recording_or_obs_id": r["source_observation_id"],
                        "external_inat_obs_id": r["source_observation_id"],
                        "original_observation_url": r["original_observation_url"],
                        "author": r["attribution"],
                        "licence": r["audio_licence"],
                        "sha256": r["audio_sha256"],
                        "duration_seconds": r["audio_duration_s"],
                        "group_key": "source_observation_id",
                        "group_id": gk,
                        "split": chosen,
                    }
                )
                cnts[chosen] += 1

    # Write expanded CSV manifests
    for split_name in ("train", "validation", "test"):
        out_p = p7_splits_dir / f"expanded_audio_{split_name}.csv"
        with out_p.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=AUDIO_SPLIT_HEADERS)
            w.writeheader()
            for row in splits[split_name]:
                w.writerow({h: row.get(h, "") for h in AUDIO_SPLIT_HEADERS})

    # Leakage verification
    seen_sha: dict[str, str] = {}
    seen_obs: dict[str, str] = {}
    leakage_ok = True
    for split_name, rows in splits.items():
        for r in rows:
            sha = (r.get("sha256") or "").strip().lower()
            if sha:
                if sha in seen_sha and seen_sha[sha] != split_name:
                    leakage_ok = False
                seen_sha[sha] = split_name
            obs = (r.get("external_inat_obs_id") or r.get("group_id") or "").strip()
            if obs:
                if obs in seen_obs and seen_obs[obs] != split_name:
                    leakage_ok = False
                seen_obs[obs] = split_name

    eligible_3way = sorted(
        sp for sp, c in expanded_species_counts.items() if c["train"] > 0 and c["validation"] > 0 and c["test"] > 0
    )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "total_expanded_audio": sum(len(v) for v in splits.values()),
        "split_counts": {k: len(v) for k, v in splits.items()},
        "total_species": len(expanded_species_counts),
        "eligible_3way_eval_species": eligible_3way,
        "insufficient_species_count": len(insufficient_species),
        "insufficient_species": insufficient_species,
        "species_split_counts": expanded_species_counts,
        "leakage_check_passed": leakage_ok,
        "stage1_test_preserved_untouched": True,
    }
    (pm.reports_dir / "stage7_split_leakage_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report
