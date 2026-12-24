"""Phase 9A — Teammate Audio Model Adapter (Zero Modifications to Teammate's Model!).

Defines a stable AudioBackendProtocol so the teammate's eventual V3 audio model plugs
in with ZERO changes to the multimodal connector. Defaults to read-only loading of the
existing preserved baseline models/audio/final/audio_best.pt.

Also provides MockAudioBackend (strictly tagged `is_mock=True`) solely for routing and
schema integration tests — NEVER presented as real biological predictions!
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
BASELINE_AUDIO_CKPT = ROOT / "models" / "audio" / "final" / "audio_best.pt"


class AudioBackendProtocol(Protocol):
    model_id: str
    version: str
    is_mock: bool

    def predict_audio(self, audio_path: Path, top_k: int = 3) -> dict[str, Any]: ...


class BaselineAudioBackend:
    """Read-only wrapper around preserved models/audio/final/audio_best.pt (no retraining!)."""

    model_id = "audio_baseline_small_bioacoustic_cnn"
    version = "1.0.0"
    is_mock = False

    def __init__(self, ckpt_path: Path = BASELINE_AUDIO_CKPT) -> None:
        self.ckpt_path = ckpt_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.available = False
        self._net = None
        self._ckpt = None
        if ckpt_path.exists():
            from src.training.audio_training import SmallBioacousticCNN
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            net = SmallBioacousticCNN(len(ckpt["class_names"]))
            net.load_state_dict(ckpt["state_dict"])
            net.to(self.device).eval()
            self._ckpt = ckpt
            self._net = net
            self.available = True

    @torch.no_grad()
    def predict_audio(self, audio_path: Path, top_k: int = 3) -> dict[str, Any]:
        if not self.available or self._net is None or self._ckpt is None:
            return {"ok": False, "model_id": self.model_id, "version": self.version, "is_mock": False, "error": "Baseline audio checkpoint missing."}
        from src.training.audio_training import _decode_to_mono_wav_array, waveform_to_logmel
        try:
            wav = _decode_to_mono_wav_array(Path(audio_path))
            spec = waveform_to_logmel(wav)
        except Exception as exc:
            return {"ok": False, "model_id": self.model_id, "version": self.version, "is_mock": False, "error": f"Audio decode failed: {exc}"}
        x = torch.from_numpy(spec).unsqueeze(0).unsqueeze(0).to(self.device)
        probs = torch.softmax(self._net(x), dim=1)[0].cpu().numpy()
        names = self._ckpt["class_names"]
        order = np.argsort(probs)[::-1][:top_k]
        cands = [
            {
                "scientific_name": names[int(i)],
                "common_name": "",
                "score": round(float(probs[int(i)]), 4),
                "is_environment": names[int(i)] == "background_environment",
            }
            for i in order
        ]
        top_lbl = cands[0]["scientific_name"]
        top_s = cands[0]["score"]
        if top_lbl == "background_environment":
            status = "environment_background"
        elif top_s >= 0.55:
            status = "known"
        elif top_s >= 0.35:
            status = "uncertain"
        else:
            status = "unknown"
        return {
            "ok": True,
            "model_id": self.model_id,
            "version": self.version,
            "is_mock": False,
            "status": status,
            "top_score": round(top_s, 4),
            "score_kind": "softmax_probability",
            "candidates": cands,
            "warnings": [
                "Baseline audio CNN resamples to 22.05 kHz (loses ultrasonic bat/insect bands) and uses a single 4s center-crop.",
                "Teammate's upgraded V3 audio model can plug directly into AudioAdapter via AudioBackendProtocol.",
            ],
        }


class MockAudioBackend:
    """EXPLICITLY LABELLED mock backend for adapter/routing tests ONLY (never real predictions!)."""

    model_id = "mock_audio_adapter_test_only"
    version = "0.0.0-mock"
    is_mock = True

    def __init__(self, label: str = "Pavo cristatus", score: float = 0.88, status: str = "known") -> None:
        self.label = label
        self.score = score
        self.status = status

    def predict_audio(self, audio_path: Path, top_k: int = 3) -> dict[str, Any]:
        return {
            "ok": True,
            "model_id": self.model_id,
            "version": self.version,
            "is_mock": True,
            "status": self.status,
            "top_score": round(float(self.score), 4),
            "score_kind": "mock_test_score",
            "candidates": [{"scientific_name": self.label, "common_name": "", "score": round(float(self.score), 4), "is_environment": self.label == "background_environment"}],
            "warnings": ["MOCK_AUDIO_BACKEND: synthetic test response ONLY — NOT a real biological prediction!"],
        }


class AudioAdapter:
    """Single connector adapter wrapping teammate's audio backend."""

    def __init__(self, backend: AudioBackendProtocol | None = None) -> None:
        self.backend = backend if backend is not None else BaselineAudioBackend()

    def predict(self, audio_path: Path | str, top_k: int = 3) -> dict[str, Any]:
        return self.backend.predict_audio(Path(audio_path), top_k=top_k)
