"""Stage 8C smoke tests: serialized classifiers, fresh-process loading, inference, and FastAPI endpoint."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.backend.api import app
from src.inference.stage8_audio_predictor import (
    _slice_5s_windows,
    load_audio_models,
    predict_birdnet_audio,
    predict_perch_audio,
    predict_soundscape,
)

ROOT = Path(__file__).resolve().parents[1]


def test_stage8c_classifiers_load_and_match_metadata() -> None:
    bundle = load_audio_models(root_dir=ROOT, load_backbones=False)
    meta = bundle["metadata"]
    assert meta["num_classes"] == 39
    assert len(meta["class_labels"]) == 39
    assert len(meta["species_details"]) == 39

    pv_clf = bundle["perch_v2"]
    bn_clf = bundle["birdnet_v3"]
    assert pv_clf.n_features_in_ == meta["models"]["perch_v2"]["embedding_dim"] == 1536
    assert bn_clf.n_features_in_ == meta["models"]["birdnet_v3"]["embedding_dim"] == 1280
    assert len(pv_clf.estimators_) == 39
    assert len(bn_clf.estimators_) == 39


def test_stage8c_fresh_python_process_load() -> None:
    code = (
        "import json; "
        "from src.inference.stage8_audio_predictor import load_audio_models; "
        "b = load_audio_models(load_backbones=False); "
        "print(json.dumps({'n_pv': b['perch_v2'].n_features_in_, 'n_bn': b['birdnet_v3'].n_features_in_, 'classes': len(b['metadata']['class_labels'])}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out == {"n_pv": 1536, "n_bn": 1280, "classes": 39}


def test_stage8c_window_slicing_and_trailing_rules() -> None:
    sr = 32000
    # 12.5 s -> 2 full 5s windows + 1 trailing 2.5s window (>=2.0s)
    w12 = _slice_5s_windows(np.zeros(int(12.5 * sr), dtype=np.float32), sr)
    assert [(w["start_time_s"], w["end_time_s"]) for w in w12] == [(0.0, 5.0), (5.0, 10.0), (10.0, 12.5)]
    # 11.0 s -> trailing 1.0s (<2.0s) skipped
    w11 = _slice_5s_windows(np.zeros(int(11.0 * sr), dtype=np.float32), sr)
    assert [(w["start_time_s"], w["end_time_s"]) for w in w11] == [(0.0, 5.0), (5.0, 10.0)]
    # 1.5 s -> raises ValueError
    with pytest.raises(ValueError, match="shorter than minimum"):
        _slice_5s_windows(np.zeros(int(1.5 * sr), dtype=np.float32), sr)


def test_stage8c_real_audio_inference_perch_and_birdnet(tmp_path: Path) -> None:
    os.environ.setdefault("APPDATA", r"D:\OotyHacks\.birdnet_appdata")
    os.environ.setdefault("KERAS_HOME", r"D:\OotyHacks\.tmp\.keras")
    # Create a 7.5 s synthetic tonal WAV at 32 kHz (1 full 5s window + 1 trailing 2.5s window)
    sr = 32000
    t = np.linspace(0, 7.5, int(7.5 * sr), endpoint=False, dtype=np.float32)
    wav = 0.2 * np.sin(2 * np.pi * 2400.0 * t).astype(np.float32)
    wav_path = tmp_path / "test_tone_7_5s.wav"
    sf.write(wav_path, wav, sr)

    pv_res = predict_perch_audio(wav_path, granularity="segment", root_dir=ROOT)
    assert pv_res["model"] == "perch_v2"
    assert pv_res["num_valid_segments"] == 2
    assert [(s["start_time_s"], s["end_time_s"]) for s in pv_res["segments"]] == [(0.0, 5.0), (5.0, 7.5)]
    assert len(pv_res["recording_predictions"]["probabilities"]) == 39
    # Verify max-pooling aggregation across segments
    first_code = next(iter(pv_res["recording_predictions"]["probabilities"]))
    expected_max = max(s["probabilities"][first_code] for s in pv_res["segments"])
    assert pv_res["recording_predictions"]["probabilities"][first_code] == expected_max

    bn_res = predict_birdnet_audio(wav_path, granularity="recording", root_dir=ROOT)
    assert bn_res["model"] == "birdnet_v3"
    assert bn_res["segments"] == []
    assert len(bn_res["recording_predictions"]["probabilities"]) == 39
    assert "expert ecological verification" in bn_res["disclaimer"]


def test_stage8c_fastapi_endpoints_and_error_handling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = TestClient(app)
    # 1. Existing endpoints still work
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    # 2. Invalid model & granularity return 400
    wav_path = tmp_path / "valid.wav"
    sf.write(wav_path, np.zeros(32000 * 5, dtype=np.float32), 32000)
    with wav_path.open("rb") as fh:
        bad_m = client.post(
            "/audio/soundscape/predict",
            files={"file": ("valid.wav", fh, "audio/wav")},
            data={"model": "unknown_model", "granularity": "segment"},
        )
    assert bad_m.status_code == 400

    with wav_path.open("rb") as fh:
        bad_g = client.post(
            "/audio/soundscape/predict",
            files={"file": ("valid.wav", fh, "audio/wav")},
            data={"model": "perch_v2", "granularity": "invalid_gran"},
        )
    assert bad_g.status_code == 400

    # 3. Empty file returns 422
    empty_path = tmp_path / "empty.wav"
    empty_path.write_bytes(b"")
    with empty_path.open("rb") as fh:
        empty_resp = client.post(
            "/audio/soundscape/predict",
            files={"file": ("empty.wav", fh, "audio/wav")},
            data={"model": "perch_v2"},
        )
    assert empty_resp.status_code == 422

    # 4. Short (<2s) audio returns 422
    short_path = tmp_path / "short.wav"
    sf.write(short_path, np.zeros(32000, dtype=np.float32), 32000)
    with short_path.open("rb") as fh:
        short_resp = client.post(
            "/audio/soundscape/predict",
            files={"file": ("short.wav", fh, "audio/wav")},
            data={"model": "perch_v2"},
        )
    assert short_resp.status_code == 422

    # 5. Valid request returns documented JSON structure (fast mocked backbone encoding)
    import src.inference.stage8_audio_predictor as pred_mod

    monkeypatch.setattr(
        pred_mod,
        "_encode_windows",
        lambda model_key, windows, sr, root: np.ones((len(windows), 1536), dtype=np.float32) / np.sqrt(1536.0),
    )
    with wav_path.open("rb") as fh:
        ok_resp = client.post(
            "/audio/soundscape/predict",
            files={"file": ("valid.wav", fh, "audio/wav")},
            data={"model": "perch_v2", "granularity": "segment", "observation_id": "obs-test-1"},
        )
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert body["model"] == "perch_v2"
    assert body["observation_id"] == "obs-test-1"
    assert body["recording_filename"] == "valid.wav"
    assert len(body["segments"]) == 1
    assert "recording_predictions" in body
    assert "disclaimer" in body
