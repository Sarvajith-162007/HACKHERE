"""Phase C: Leakage-safe recording-held-out & site-held-out splitting + cross-dataset SHA audit."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.path_manager import PathManager


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _load_stage1_to_7_audio_shas(root: Path) -> set[str]:
    shas: set[str] = set()
    for fn in ("phase3_audio_manifest.csv", "phase3b_audio_manifest.csv", "phase3c_audio_manifest.csv"):
        p = root / "datasets/metadata" / fn
        if p.exists():
            for r in _read_csv(p):
                if r.get("sha256"):
                    shas.add(r["sha256"].strip().lower())
    p6 = root / "datasets/phase6/multimodal_observations.csv"
    if p6.exists():
        for r in _read_csv(p6):
            if r.get("audio_sha256"):
                shas.add(r["audio_sha256"].strip().lower())
    return shas


def _check_cross_dataset_duplicates(pm: PathManager) -> int:
    prior_shas = _load_stage1_to_7_audio_shas(pm.root)
    ss_dir = pm.datasets_dir / "audio" / "soundscape_data"
    overlap = 0
    for f in ss_dir.glob("*.flac"):
        h = hashlib.sha256()
        with f.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        if h.hexdigest().lower() in prior_shas:
            overlap += 1
    return overlap


def _write_split_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _split_by_group(
    segments: list[dict[str, str]],
    group_col: str,
    seed: int = 42,
) -> tuple[dict[str, list[dict[str, str]]], dict[str, Any]]:
    by_group: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in segments:
        by_group[r[group_col]].append(r)

    gkeys = sorted(by_group.keys())
    rng = random.Random(seed)
    rng.shuffle(gkeys)

    n_g = len(gkeys)
    n_tr = int(round(n_g * 0.70))
    n_va = int(round(n_g * 0.15))

    assignments: dict[str, str] = {}
    for idx, gk in enumerate(gkeys):
        if idx < n_tr:
            assignments[gk] = "train"
        elif idx < n_tr + n_va:
            assignments[gk] = "validation"
        else:
            assignments[gk] = "test"

    splits: dict[str, list[dict[str, str]]] = {"train": [], "validation": [], "test": []}
    sp_recs: dict[str, dict[str, set[str]]] = defaultdict(lambda: {"train": set(), "validation": set(), "test": set()})
    sp_segs: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "validation": 0, "test": 0})

    for gk, rows in by_group.items():
        sp_name = assignments[gk]
        for r in rows:
            splits[sp_name].append(r)
            for code in r["ebird_codes"].split("|"):
                if code:
                    sp_recs[code][sp_name].add(r["recording_filename"])
                    sp_segs[code][sp_name] += 1

    # Eligible species: >= 3 recordings in train AND >= 1 in val AND >= 1 in test
    eligible_species = sorted(
        code
        for code, rec_sets in sp_recs.items()
        if len(rec_sets["train"]) >= 3 and len(rec_sets["validation"]) >= 1 and len(rec_sets["test"]) >= 1
    )
    excluded_species = sorted(set(sp_recs.keys()) - set(eligible_species))

    # Leakage verification
    seen_rec: dict[str, str] = {}
    seen_grp: dict[str, str] = {}
    leakage_ok = True
    for sname, rows in splits.items():
        for r in rows:
            rec = r["recording_filename"]
            grp = r[group_col]
            if rec in seen_rec and seen_rec[rec] != sname:
                leakage_ok = False
            seen_rec[rec] = sname
            if grp in seen_grp and seen_grp[grp] != sname:
                leakage_ok = False
            seen_grp[grp] = sname

    stats = {
        "group_column": group_col,
        "total_groups": n_g,
        "split_group_counts": dict(Counter(assignments.values())),
        "split_segment_counts": {k: len(v) for k, v in splits.items()},
        "eligible_species_count": len(eligible_species),
        "eligible_species": eligible_species,
        "excluded_insufficient_species_count": len(excluded_species),
        "excluded_insufficient_species": excluded_species,
        "leakage_check_passed": leakage_ok,
    }
    return splits, stats


def run_phase8_splits(root_dir: str | Path | None = None, seed: int = 42) -> dict[str, Any]:
    """Generate both recording-held-out and site-held-out Stage 8 splits."""
    pm = PathManager.from_root(root_dir)
    seg_path = pm.datasets_dir / "phase8" / "segments" / "soundscape_segments.csv"
    segments = _read_csv(seg_path)
    fieldnames = list(segments[0].keys()) if segments else []

    cross_dups = _check_cross_dataset_duplicates(pm)

    rec_splits, rec_stats = _split_by_group(segments, "recording_filename", seed=seed)
    for sname, rows in rec_splits.items():
        _write_split_csv(pm.datasets_dir / "phase8" / "splits" / "recording_heldout" / f"{sname}.csv", rows, fieldnames)

    site_splits, site_stats = _split_by_group(segments, "site_code", seed=seed)
    for sname, rows in site_splits.items():
        _write_split_csv(pm.datasets_dir / "phase8" / "splits" / "site_heldout" / f"{sname}.csv", rows, fieldnames)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "cross_dataset_sha256_duplicates_vs_stage1_7": cross_dups,
        "recording_heldout": rec_stats,
        "site_heldout": site_stats,
    }
    rep_path = pm.datasets_dir / "phase8" / "reports" / "phase8_split_leakage_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
