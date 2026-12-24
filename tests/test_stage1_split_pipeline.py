"""Offline unit tests for Stage 1 leakage-resistant image and audio splits."""

from __future__ import annotations

import csv
from pathlib import Path

from src.preprocessing.stage1_split_pipeline import (
    prepare_image_records_for_splitting,
    split_audio_records,
    write_audio_split_manifests,
)
from src.preprocessing.dataset_splitter import split_kingdom_records


def _make_img(idx: int, species: str, obs_id: str, dhash: str, kingdom: str = "animals") -> dict[str, str]:
    return {
        "image_id": f"img_{idx}",
        "relative_image_path": f"datasets/{kingdom}/cat/{species}/img_{idx}.jpg",
        "kingdom": kingdom,
        "biological_category": "birds" if kingdom == "animals" else "trees",
        "species_id": species,
        "scientific_name": species.replace("_", " ").title(),
        "common_name": species,
        "dataset_source": "iNaturalist_API",
        "original_image_id": obs_id,
        "original_observation_id": obs_id,
        "collection_or_recording_id": obs_id,
        "location_id": "",
        "licence": "CC-BY",
        "dhash": dhash,
        "validation_status": "valid",
    }


def test_near_duplicate_dhash_kept_in_same_split() -> None:
    # 12 records: 0 and 1 have different obs_id but identical dhash -> must stay in same split
    records = [_make_img(0, "pavo_cristatus", "obs_a", "0000000000000000")]
    records.append(_make_img(1, "pavo_cristatus", "obs_b", "0000000000000001"))  # Hamming dist 1
    for i in range(2, 12):
        # Distinct dHashes (> 4 Hamming bits apart)
        dh = f"{i * 0x1111111111111111 & 0xFFFFFFFFFFFFFFFF:016x}"
        records.append(_make_img(i, "pavo_cristatus", f"obs_{i}", dh))

    prepared = prepare_image_records_for_splitting(records, dhash_threshold=4)
    splits, report = split_kingdom_records(prepared, kingdom="animals", random_seed=42)
    assert report.leakage_check_passed is True

    loc = {r["image_id"]: r["split"] for rows in splits.values() for r in rows}
    assert loc["img_0"] == loc["img_1"]


def test_audio_split_keeps_observations_together_and_flags_low_sample(tmp_path: Path) -> None:
    audio_recs = []
    # 10 recordings for species A (2 share external_inat_obs_id="obs_shared")
    for i in range(10):
        obs = "obs_shared" if i in (0, 1) else f"obs_{i}"
        audio_recs.append(
            {
                "candidate_id": f"aud_{i}",
                "local_relative_path": f"datasets/audio/birds/sp_a/aud_{i}.wav",
                "derived_mp3_relative_path": f"datasets/audio/mp3/birds/Sp_a/aud_{i}.mp3",
                "kingdom": "animals",
                "biological_category": "birds",
                "species_id": "sp_a",
                "scientific_name": "Species a",
                "common_name": "Sp A",
                "dataset_source": "iNaturalist_Sound",
                "recording_or_obs_id": f"rec_{i}",
                "external_inat_obs_id": obs,
                "original_observation_url": f"https://www.inaturalist.org/observations/{obs}",
                "author": "recordist",
                "licence_normalized": "CC-BY",
                "sha256": f"sha_{i}",
                "duration_seconds": "10.0",
            }
        )
    # 1 recording for species B -> must stay in train and be flagged insufficient
    audio_recs.append(
        {
            "candidate_id": "aud_b0",
            "local_relative_path": "datasets/audio/amphibians/sp_b/aud_b0.wav",
            "derived_mp3_relative_path": "datasets/audio/mp3/amphibians/Sp_b/aud_b0.mp3",
            "kingdom": "animals",
            "biological_category": "amphibians",
            "species_id": "sp_b",
            "scientific_name": "Species b",
            "common_name": "Sp B",
            "dataset_source": "iNaturalist_Sound",
            "recording_or_obs_id": "rec_b0",
            "external_inat_obs_id": "obs_b0",
            "original_observation_url": "",
            "author": "recordist",
            "licence_normalized": "CC0",
            "sha256": "sha_b0",
            "duration_seconds": "5.0",
        }
    )

    splits, report = split_audio_records(audio_recs, random_seed=42)
    assert report.leakage_check_passed is True
    assert report.total_unique_originals == 11
    assert report.total_derived_mp3_linked == 11
    assert any(item["species_id"] == "sp_b" for item in report.insufficient_species)

    loc = {r["audio_id"]: r["split"] for rows in splits.values() for r in rows}
    assert loc["aud_0"] == loc["aud_1"]
    assert loc["aud_b0"] == "train"

    written = write_audio_split_manifests(splits, tmp_path)
    assert (tmp_path / "audio_train.csv").exists()
    with written["train"].open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
        assert all(r["derived_mp3_relative_path"] for r in rows)


def test_generated_workspace_splits_have_zero_leakage() -> None:
    splits_dir = Path(__file__).resolve().parents[1] / "datasets" / "splits"
    if not (splits_dir / "animals_train.csv").exists():
        return

    # Verify animal + plant image splits
    for kingdom, expected_total in (("animals", 3461), ("plants", 784)):
        seen_obs: dict[str, str] = {}
        seen_groups: dict[tuple[str, str], str] = {}
        total = 0
        for split_name in ("train", "validation", "test"):
            with (splits_dir / f"{kingdom}_{split_name}.csv").open(encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    total += 1
                    assert "wildintel" not in row["relative_image_path"].lower()
                    assert row["split"] == split_name
                    obs = row["original_image_id"]
                    if obs in seen_obs:
                        assert seen_obs[obs] == split_name
                    seen_obs[obs] = split_name
                    gkey = (row["group_key"], row["group_id"])
                    if gkey in seen_groups:
                        assert seen_groups[gkey] == split_name
                    seen_groups[gkey] = split_name
        assert total == expected_total

    # Verify audio splits (106 unique originals, 106 MP3 linked, zero SHA/obs leakage)
    seen_sha: dict[str, str] = {}
    seen_aud_group: dict[tuple[str, str], str] = {}
    aud_total = 0
    for split_name in ("train", "validation", "test"):
        with (splits_dir / f"audio_{split_name}.csv").open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                aud_total += 1
                assert row["derived_mp3_relative_path"]
                assert row["split"] == split_name
                sha = row["sha256"]
                if sha in seen_sha:
                    assert seen_sha[sha] == split_name
                seen_sha[sha] = split_name
                gk = (row["group_key"], row["group_id"])
                if gk in seen_aud_group:
                    assert seen_aud_group[gk] == split_name
                seen_aud_group[gk] = split_name
    assert aud_total == 106
