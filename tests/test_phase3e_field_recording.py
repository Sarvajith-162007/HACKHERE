"""Offline unit tests for Phase 3E field-recording preparation outputs and metadata gates."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.dataset.phase3e_field_recording_ingest import validate_field_recording_metadata


def _valid_row(**overrides: str) -> dict[str, str]:
    row = {
        "recording_id": "FIELD_OC_20261221_001",
        "scientific_name": "Ocypode ceratophthalmus",
        "common_name": "Horned Ghost Crab",
        "animal_category": "aquatic",
        "identification_evidence": "photo_and_video",
        "direct_visual_observation": "yes",
        "identification_confidence": "high",
        "permission_confirmed": "yes",
        "licence_permitted": "CC-BY",
        "attribution_text": "Observer Name (CC BY 4.0)",
        "validation_status": "verified",
    }
    row.update(overrides)
    return row


def test_validate_field_recording_metadata_enforces_ethics_and_licence() -> None:
    assert validate_field_recording_metadata(_valid_row())[0] is True
    assert validate_field_recording_metadata(_valid_row(licence_permitted="CC0", attribution_text=""))[0] is True

    assert validate_field_recording_metadata(_valid_row(validation_status="unverified"))[0] is False
    assert validate_field_recording_metadata(_valid_row(identification_confidence="low"))[0] is False
    assert validate_field_recording_metadata(_valid_row(direct_visual_observation="no"))[0] is False
    assert validate_field_recording_metadata(_valid_row(permission_confirmed="no"))[0] is False
    assert validate_field_recording_metadata(_valid_row(licence_permitted="CC-BY-NC"))[0] is False
    assert validate_field_recording_metadata(_valid_row(attribution_text=""))[0] is False


def test_phase3e_feasibility_and_template_outputs_exist() -> None:
    root = Path(".")
    feas_path = root / "datasets/metadata/phase3e_species_acoustic_feasibility.csv"
    tmpl_path = root / "datasets/metadata/phase3e_recording_metadata_template.csv"
    rep_path = root / "datasets/reports/phase3e_report.json"

    with feas_path.open("r", encoding="utf-8", newline="") as fh:
        feas_rows = list(csv.DictReader(fh))
    assert len(feas_rows) == 9

    with tmpl_path.open("r", encoding="utf-8", newline="") as fh:
        hdrs = next(csv.reader(fh))
    for req in ("recording_id", "scientific_name", "licence_permitted", "permission_confirmed", "direct_visual_observation"):
        assert req in hdrs

    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["new_audio_downloaded"] == 0
    assert rep["synthetic_audio_created"] == 0
