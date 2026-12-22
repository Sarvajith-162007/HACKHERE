"""Fast GPU-accelerated bioacoustic CNN trained on Log-Mel spectrograms.

Uses stdlib ``wave`` + already-installed headless VLC decoder fallback (for MP3/OGG/M4A)
and pure NumPy/SciPy/PyTorch Mel filterbank — zero librosa/soundfile dependency needed.
Trains on 9 animal species + 1 ``background_environment`` class (10 classes total).
"""

from __future__ import annotations

import csv
import json
import random
import subprocess
import tempfile
import time
import wave
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import resample_poly, stft
from torch.utils.data import DataLoader, Dataset

from src.evaluation.classification_metrics import compute_classification_metrics, save_metrics_json
from src.evaluation.evaluation_report import write_eval_summary_md

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VLC_EXE = Path(r"C:\Program Files\VideoLAN\VLC\vlc.exe")
SAMPLE_RATE = 22050
CLIP_SECONDS = 4.0
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 512


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _decode_to_mono_wav_array(audio_path: Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any audio file (WAV/MP3/OGG/M4A/FLAC) to float32 mono waveform via wave or VLC."""
    def read_pcm_wav(wp: Path) -> tuple[np.ndarray, int]:
        with wave.open(str(wp), "rb") as wf:
            ch = wf.getnchannels()
            sr = wf.getframerate()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif sw == 1:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported sample width: {sw}")
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        return arr, sr

    arr: np.ndarray | None = None
    sr = target_sr
    if audio_path.suffix.lower() == ".wav":
        try:
            arr, sr = read_pcm_wav(audio_path)
        except Exception:
            arr = None
    if arr is None:
        if not VLC_EXE.exists():
            raise RuntimeError(f"Cannot decode {audio_path}: VLC not found at {VLC_EXE}")
        with tempfile.TemporaryDirectory() as td:
            out_wav = Path(td) / "decoded.wav"
            cmd = [
                str(VLC_EXE), "-I", "dummy", "--no-video", "--play-and-exit", "--quiet",
                str(audio_path),
                f"--sout=#transcode{{acodec=s16l,channels=1,samplerate={target_sr}}}:standard{{access=file,mux=wav,dst={out_wav}}}",
            ]
            subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)
            if not out_wav.exists() or out_wav.stat().st_size < 100:
                raise RuntimeError(f"VLC failed decoding {audio_path}")
            arr, sr = read_pcm_wav(out_wav)

    if sr != target_sr and len(arr) > 0:
        from math import gcd
        g = gcd(sr, target_sr)
        arr = resample_poly(arr, target_sr // g, sr // g).astype(np.float32)
    return arr


def _mel_filterbank(sr: int = SAMPLE_RATE, n_fft: int = N_FFT, n_mels: int = N_MELS) -> np.ndarray:
    def hz_to_mel(hz): return 2595.0 * np.log10(1.0 + hz / 700.0)
    def mel_to_hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mel_pts = np.linspace(hz_to_mel(50.0), hz_to_mel(sr / 2.0), n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        fl, fc, fr = bins[m - 1], bins[m], bins[m + 1]
        if fc > fl:
            fb[m - 1, fl:fc] = (np.arange(fl, fc) - fl) / (fc - fl)
        if fr > fc:
            fb[m - 1, fc:fr] = (fr - np.arange(fc, fr)) / (fr - fc)
    return fb


_MEL_FB = _mel_filterbank()


def waveform_to_logmel(wav: np.ndarray) -> np.ndarray:
    if len(wav) < CLIP_SAMPLES:
        wav = np.pad(wav, (0, CLIP_SAMPLES - len(wav)))
    wav = wav[:CLIP_SAMPLES]
    peak = float(np.max(np.abs(wav)))
    if peak > 1e-6:
        wav = wav / peak
    _, _, Z = stft(wav, fs=SAMPLE_RATE, nperseg=N_FFT, noverlap=N_FFT - HOP_LENGTH, boundary=None)
    power = (np.abs(Z) ** 2).astype(np.float32)
    # Match frequency bins
    if power.shape[0] != _MEL_FB.shape[1]:
        power = power[: _MEL_FB.shape[1], :]
    mel = _MEL_FB @ power
    log_mel = np.log(mel + 1e-6).astype(np.float32)
    mu, sd = float(log_mel.mean()), float(log_mel.std()) + 1e-6
    return ((log_mel - mu) / sd).astype(np.float32)


class AudioSpectrogramDataset(Dataset):
    def __init__(self, items: list[tuple[np.ndarray, int]], train: bool = True) -> None:
        self.items = items
        self.train = train

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        wav, label = self.items[idx]
        if len(wav) > CLIP_SAMPLES:
            if self.train:
                start = random.randint(0, len(wav) - CLIP_SAMPLES)
            else:
                start = (len(wav) - CLIP_SAMPLES) // 2
            seg = wav[start : start + CLIP_SAMPLES]
        else:
            seg = wav
        spec = waveform_to_logmel(seg)
        if self.train:
            # Light SpecAugment
            if random.random() < 0.5:
                f0 = random.randint(0, N_MELS - 8)
                spec[f0 : f0 + random.randint(2, 8), :] = 0.0
            if random.random() < 0.5 and spec.shape[1] > 16:
                t0 = random.randint(0, spec.shape[1] - 12)
                spec[:, t0 : t0 + random.randint(4, 12)] = 0.0
        return torch.from_numpy(spec).unsqueeze(0), label


class SmallBioacousticCNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 192, 3, padding=1), nn.BatchNorm2d(192), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.35), nn.Linear(192, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def train_audio_model(epochs: int = 35, lr: float = 1e-3, seed: int = 42) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = PROJECT_ROOT / "datasets" / "splits"
    exp_dir = PROJECT_ROOT / "experiments" / "audio"
    final_path = PROJECT_ROOT / "models" / "audio" / "final" / "audio_best.pt"
    exp_dir.mkdir(parents=True, exist_ok=True)
    final_path.parent.mkdir(parents=True, exist_ok=True)

    tr_rows = _read_csv(splits / "audio_train.csv")
    va_rows = _read_csv(splits / "audio_validation.csv")
    te_rows = _read_csv(splits / "audio_test.csv")

    class_names = sorted({r["class_label"] for r in tr_rows})
    lbl_map = {c: i for i, c in enumerate(class_names)}

    def load_waveforms(rows: list[dict[str, str]]) -> list[tuple[np.ndarray, int]]:
        def _load_one(r: dict[str, str]) -> tuple[np.ndarray, int] | tuple[str, str]:
            p = PROJECT_ROOT / r["relative_audio_path"]
            if not p.exists():
                return ("missing", p.name)
            try:
                wav = _decode_to_mono_wav_array(p)
                if len(wav) > 0:
                    return (wav, lbl_map[r["class_label"]])
                return ("empty", p.name)
            except Exception as exc:
                return ("err", f"{p.name}: {exc}")

        out: list[tuple[np.ndarray, int]] = []
        skipped = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            for res in pool.map(_load_one, rows):
                if isinstance(res[0], np.ndarray):
                    out.append(res)  # type: ignore[arg-type]
                else:
                    skipped += 1
                    if res[0] == "err":
                        print(f"  [audio skip] {res[1]}", flush=True)
        if skipped:
            print(f"  Skipped {skipped} undecodable clips", flush=True)
        return out

    print("[audio] Decoding audio waveforms once into RAM (120 short clips max)...", flush=True)
    tr_items = load_waveforms(tr_rows)
    va_items = load_waveforms(va_rows)
    te_items = load_waveforms(te_rows)
    print(f"[audio] Loaded train={len(tr_items)} val={len(va_items)} test={len(te_items)} classes={len(class_names)} on {device}", flush=True)

    # Expand small training set with 4x random crops per epoch via repeated list
    tr_loader = DataLoader(AudioSpectrogramDataset(tr_items * 4, train=True), batch_size=16, shuffle=True, num_workers=0)
    va_loader = DataLoader(AudioSpectrogramDataset(va_items, train=False), batch_size=16, shuffle=False, num_workers=0)
    te_loader = DataLoader(AudioSpectrogramDataset(te_items, train=False), batch_size=16, shuffle=False, num_workers=0)

    counts = Counter(y for _, y in tr_items)
    total = sum(counts.values())
    weights = torch.tensor([total / (len(class_names) * max(counts[i], 1)) for i in range(len(class_names))], dtype=torch.float32, device=device)

    model = SmallBioacousticCNN(len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    t0 = time.time()
    best_val_acc = -1.0
    best_state = None
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        n = 0
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(y)
            n += len(y)
        scheduler.step()

        model.eval()
        vp, vy = [], []
        with torch.no_grad():
            for x, y in va_loader:
                probs = torch.softmax(model(x.to(device)), dim=1).cpu().numpy()
                vp.append(probs)
                vy.extend(int(v) for v in y)
        v_probs = np.concatenate(vp, axis=0)
        val_acc = float(np.mean(np.argmax(v_probs, axis=1) == np.asarray(vy)))
        history.append({"epoch": ep, "train_loss": round(loss_sum / max(n, 1), 4), "val_acc": round(val_acc, 4)})
        if ep in (1, 10, 20, 30, epochs) or val_acc > best_val_acc:
            print(f"  Epoch {ep}/{epochs}: loss={loss_sum/max(n,1):.4f} val_acc={val_acc*100:.2f}%", flush=True)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_secs = round(time.time() - t0, 1)
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    tp, ty = [], []
    with torch.no_grad():
        for x, y in te_loader:
            probs = torch.softmax(model(x.to(device)), dim=1).cpu().numpy()
            tp.append(probs)
            ty.extend(int(v) for v in y)
    t_probs = np.concatenate(tp, axis=0)
    test_metrics = compute_classification_metrics(ty, t_probs, class_names, exp_dir, prefix="test")

    torch.save({
        "task_name": "audio_10_classes",
        "backbone": "SmallBioacousticCNN_LogMel",
        "class_names": class_names,
        "sample_rate": SAMPLE_RATE,
        "clip_seconds": CLIP_SECONDS,
        "n_mels": N_MELS,
        "best_val_acc": round(best_val_acc, 4),
        "state_dict": best_state,
    }, final_path)

    full = {
        "task_name": "audio_10_classes",
        "backbone": "SmallBioacousticCNN_LogMel",
        "device": str(device),
        "epochs": epochs,
        "train_seconds": train_secs,
        "best_val_acc": round(best_val_acc, 4),
        "model_path": str(final_path.relative_to(PROJECT_ROOT).as_posix()),
        "history": history,
        "test_metrics": test_metrics,
        "open_set_unknown_rejection": {"available": False},
    }
    save_metrics_json(full, exp_dir / "metrics.json")
    write_eval_summary_md(exp_dir, "Evaluation Report — Bioacoustic Audio Classifier", full)
    print(f"[audio] DONE in {train_secs}s | TEST Top-1={test_metrics['top1_accuracy']*100:.2f}% Top-3={test_metrics['top3_accuracy']*100:.2f}% Macro-F1={test_metrics['macro_f1']*100:.2f}%", flush=True)
    return full


def main() -> None:
    train_audio_model()


if __name__ == "__main__":
    main()
