"""Phase B: Annotation-based multilabel 5-second audio segmentation & QC.

Reads ``datasets/audio/soundscape_data/annotation.csv`` and ``species.csv``:
- Rejects zero-duration / invalid timestamps (``end <= start`` or ``start < 0``).
- Excludes unmapped species codes (e.g. ``????``) explicitly.
- Preserves time-frequency bounds (min low_freq_hz, max high_freq_hz),
  recording IDs, site codes, and annotation IDs.
- Aggregates overlapping calls inside 5.0 s windows into multilabel targets.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import soundfile as sf

from src.utils.path_manager import PathManager

WINDOW_SIZE_S = 5.0
FILENAME_RE = re.compile(r"^WGH_(\d+)_(\d+)_(\d{8})_(\d{6})\.flac$", re.IGNORECASE)

SEGMENT_HEADERS: list[str] = [
    "segment_id",
    "recording_filename",
    "recording_id",
    "site_code",
    "recording_date",
    "recording_time",
    "start_time_s",
    "end_time_s",
    "duration_s",
    "sample_rate_hz",
    "channels",
    "ebird_codes",
    "scientific_names",
    "num_species",
    "num_annotations",
    "annotation_ids",
    "min_low_freq_hz",
    "max_high_freq_hz",
]


def parse_soundscape_filename(filename: str) -> tuple[str, str, str, str]:
    """Return ``(recording_id, site_code, date_yyyymmdd, time_hhmmss)``."""
    m = FILENAME_RE.match(filename.strip())
    if not m:
        return "", "", "", ""
    return m.group(1), m.group(2), m.group(3), m.group(4)


def run_phase8_segmentation(
    root_dir: str | Path | None = None,
    window_size_s: float = WINDOW_SIZE_S,
) -> dict[str, Any]:
    """Extract valid multilabel 5.0 s windows from annotated Western Ghats soundscapes."""
    pm = PathManager.from_root(root_dir)
    ss_dir = pm.datasets_dir / "audio" / "soundscape_data"
    out_dir = pm.datasets_dir / "phase8" / "segments"
    out_dir.mkdir(parents=True, exist_ok=True)

    species_map: dict[str, dict[str, str]] = {}
    with (ss_dir / "species.csv").open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            code = r["Species eBird Code"].strip()
            species_map[code] = {
                "scientific_name": r["Scientific Name"].strip(),
                "common_name": r["Common Name"].strip(),
            }

    file_meta: dict[str, dict[str, Any]] = {}
    for f in sorted(ss_dir.glob("*.flac")):
        info = sf.info(str(f))
        rec_id, site, dt, tm = parse_soundscape_filename(f.name)
        file_meta[f.name] = {
            "duration_s": float(info.duration),
            "sample_rate_hz": int(info.samplerate),
            "channels": int(info.channels),
            "recording_id": rec_id,
            "site_code": site,
            "recording_date": dt,
            "recording_time": tm,
        }

    exclusions = Counter()
    window_buckets: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)

    with (ss_dir / "annotation.csv").open("r", encoding="utf-8", newline="") as fh:
        for ann_idx, r in enumerate(csv.DictReader(fh), start=1):
            fn = r["Filename"].strip()
            code = r["Species eBird Code"].strip()
            if fn not in file_meta:
                exclusions["missing_audio_file"] += 1
                continue
            if code not in species_map:
                exclusions[f"unmapped_species:{code}"] += 1
                continue
            st = float(r["Start Time (s)"])
            en = float(r["End Time (s)"])
            dur_f = file_meta[fn]["duration_s"]
            if st < 0 or en <= st:
                exclusions["invalid_zero_or_negative_duration"] += 1
                continue
            if st >= dur_f:
                exclusions["start_beyond_file_duration"] += 1
                continue
            en_clamped = min(en, dur_f)
            lo_hz = float(r["Low Freq (Hz)"])
            hi_hz = float(r["High Freq (Hz)"])

            w_start = int(st // window_size_s)
            w_end = int(max(st, en_clamped - 1e-6) // window_size_s)
            for w_idx in range(w_start, w_end + 1):
                if (w_idx + 1) * window_size_s > dur_f + 0.05:
                    # Skip partial trailing sliver < window_size_s if beyond file end
                    if dur_f - w_idx * window_size_s < 2.0:
                        exclusions["trailing_short_window_lt_2s"] += 1
                        continue
                window_buckets[(fn, w_idx)].append(
                    {
                        "ann_id": f"ann_{ann_idx}",
                        "code": code,
                        "sci": species_map[code]["scientific_name"],
                        "low_hz": lo_hz,
                        "high_hz": hi_hz,
                    }
                )

    segment_rows: list[dict[str, Any]] = []
    multi_species_windows = 0
    for (fn, w_idx), items in sorted(window_buckets.items()):
        fm = file_meta[fn]
        t0 = round(w_idx * window_size_s, 3)
        t1 = round(min((w_idx + 1) * window_size_s, fm["duration_s"]), 3)
        if t1 - t0 < 2.0:
            exclusions["window_lt_2s"] += 1
            continue
        codes = sorted({it["code"] for it in items})
        scis = [species_map[c]["scientific_name"] for c in codes]
        if len(codes) > 1:
            multi_species_windows += 1
        segment_rows.append(
            {
                "segment_id": f"{Path(fn).stem}_w{w_idx:03d}",
                "recording_filename": fn,
                "recording_id": fm["recording_id"],
                "site_code": fm["site_code"],
                "recording_date": fm["recording_date"],
                "recording_time": fm["recording_time"],
                "start_time_s": t0,
                "end_time_s": t1,
                "duration_s": round(t1 - t0, 3),
                "sample_rate_hz": fm["sample_rate_hz"],
                "channels": fm["channels"],
                "ebird_codes": "|".join(codes),
                "scientific_names": "|".join(scis),
                "num_species": len(codes),
                "num_annotations": len(items),
                "annotation_ids": "|".join(it["ann_id"] for it in items),
                "min_low_freq_hz": min(it["low_hz"] for it in items),
                "max_high_freq_hz": max(it["high_hz"] for it in items),
            }
        )

    seg_csv = out_dir / "soundscape_segments.csv"
    with seg_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SEGMENT_HEADERS)
        w.writeheader()
        w.writerows(segment_rows)

    qc = {
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "window_size_s": window_size_s,
        "total_valid_segments": len(segment_rows),
        "multilabel_segments_gt1_species": multi_species_windows,
        "unique_recordings_represented": len({r["recording_filename"] for r in segment_rows}),
        "unique_sites_represented": len({r["site_code"] for r in segment_rows}),
        "exclusions": dict(exclusions),
    }
    (out_dir / "soundscape_segmentation_qc.json").write_text(json.dumps(qc, indent=2), encoding="utf-8")
    return qc
