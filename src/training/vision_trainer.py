"""Fast GPU-accelerated transfer-learning trainer for biodiversity image classifiers.

Uses pretrained torchvision EfficientNet-B0 / MobileNetV3-Large with AMP mixed precision,
cosine LR schedule, label smoothing, class weighting, and open-set unknown-species
rejection evaluation against unseen WildINTEL / Stage 2B taxa.
"""

from __future__ import annotations

import csv
import json
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from src.evaluation.classification_metrics import (
    compute_classification_metrics,
    compute_open_set_metrics,
    save_metrics_json,
)
from src.evaluation.evaluation_report import write_eval_summary_md

PROJECT_ROOT = Path(__file__).resolve().parents[2]
THUMB_CACHE_DIR = PROJECT_ROOT / "experiments" / ".thumb_cache"
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]


def _thumb_path_for(rel_path: str) -> Path:
    h = hashlib.sha1(rel_path.replace("\\", "/").encode("utf-8")).hexdigest()
    return THUMB_CACHE_DIR / h[:2] / f"{h}.jpg"


def ensure_thumb_cache(rows: list[dict[str, str]], short_side: int = 256, root: Path = PROJECT_ROOT) -> dict[str, Path]:
    """Build a reusable non-destructive RGB JPEG thumbnail cache outside datasets/."""
    THUMB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rel_paths = sorted({(r.get("relative_image_path") or r.get("local_file_path") or "") for r in rows if (r.get("relative_image_path") or r.get("local_file_path"))})
    mapping: dict[str, Path] = {}
    todo: list[tuple[str, Path, Path]] = []
    for rel in rel_paths:
        tp = _thumb_path_for(rel)
        mapping[rel] = tp
        if not tp.exists():
            todo.append((rel, root / rel, tp))

    if todo:
        t0 = time.time()
        def _build_one(item: tuple[str, Path, Path]) -> tuple[str, bool]:
            rel, src, dst = item
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(src) as im:
                    img = im.convert("RGB")
                    w, h = img.size
                    if min(w, h) > short_side:
                        scale = short_side / float(min(w, h))
                        img = img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.BILINEAR)
                    tmp = dst.with_suffix(".tmp")
                    img.save(tmp, format="JPEG", quality=92)
                    tmp.replace(dst)
                return rel, True
            except Exception:
                return rel, False

        built = 0
        fallback = 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            for rel, ok in pool.map(_build_one, todo):
                if ok:
                    built += 1
                else:
                    fallback += 1
                    mapping[rel] = root / rel
        print(f"  [thumb cache] built={built} fallback={fallback} in {round(time.time()-t0, 1)}s", flush=True)
    return mapping


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ManifestImageDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        label_to_idx: dict[str, int] | None,
        transform: Any,
        root: Path = PROJECT_ROOT,
        path_map: dict[str, Path] | None = None,
    ) -> None:
        self.rows = rows
        self.label_to_idx = label_to_idx
        self.transform = transform
        self.root = root
        self.path_map = path_map or {}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        rel = r.get("relative_image_path") or r.get("local_file_path") or ""
        p = self.path_map.get(rel, self.root / rel)
        with Image.open(p) as im:
            img = im.convert("RGB")
        x = self.transform(img)
        if self.label_to_idx is None:
            return x, 0
        y = self.label_to_idx[r["scientific_name"]]
        return x, y


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def build_backbone(backbone: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if backbone == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        net = models.efficientnet_b0(weights=weights)
        in_f = net.classifier[1].in_features
        net.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_f, num_classes))
        return net
    if backbone == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        net = models.MobileNet_V3_Large(weights=weights) if hasattr(models, "MobileNet_V3_Large") else models.mobilenet_v3_large(weights=weights)
        in_f = net.classifier[3].in_features
        net.classifier[3] = nn.Linear(in_f, num_classes)
        return net
    raise ValueError(f"Unsupported backbone: {backbone}")


@torch.no_grad()
def predict_probs(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[list[int], np.ndarray]:
    model.eval()
    ys: list[int] = []
    probs_all: list[np.ndarray] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(x)
            probs = torch.softmax(logits, dim=1)
        probs_all.append(probs.float().cpu().numpy())
        ys.extend(int(v) for v in y)
    return ys, np.concatenate(probs_all, axis=0) if probs_all else np.zeros((0, 1))


def load_unknown_eval_rows(known_species: set[str], max_unknown: int = 120) -> list[dict[str, str]]:
    """Collect genuinely unseen species images (WildINTEL Spain + Stage 2B new taxa) for open-set evaluation."""
    rows: list[dict[str, str]] = []
    # Unseen Stage 2B diverse species (34 biological groups!)
    s2b_img_log = PROJECT_ROOT / "reports" / "stage2b_acquisition" / "image_acquisition_log.csv"
    if s2b_img_log.exists():
        for r in _read_csv(s2b_img_log):
            if r["accepted_scientific_name"] not in known_species:
                p = PROJECT_ROOT / r["local_file_path"]
                if p.exists():
                    rows.append({"local_file_path": r["local_file_path"], "scientific_name": r["accepted_scientific_name"]})
    # Unseen Phase 5H WildINTEL Spain camera-trap images (different domain & species!)
    p5h = PROJECT_ROOT / "datasets" / "phase5h" / "camera_trap" / "wildintel_camtrapdp" / "manifests" / "phase5h_acquisition_manifest.csv"
    if p5h.exists():
        for r in _read_csv(p5h):
            sci = (r.get("scientificName") or "").strip()
            if sci not in known_species and r.get("local_relative_path"):
                p = PROJECT_ROOT / r["local_relative_path"]
                if p.exists():
                    rows.append({"local_file_path": r["local_relative_path"], "scientific_name": sci or "blank_or_unknown"})
    random.Random(42).shuffle(rows)
    return rows[:max_unknown]


def train_vision_model(
    *,
    task_name: str,
    train_csv: Path,
    val_csv: Path,
    test_csv: Path,
    final_model_path: Path,
    exp_dir: Path,
    backbone: str = "efficientnet_b0",
    epochs: int = 6,
    batch_size: int = 32,
    lr: float = 3e-4,
    img_size: int = 224,
    seed: int = 42,
    eval_open_set: bool = True,
) -> dict[str, Any]:
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_dir.mkdir(parents=True, exist_ok=True)
    final_model_path.parent.mkdir(parents=True, exist_ok=True)

    train_rows = [r for r in _read_csv(train_csv) if (PROJECT_ROOT / r["relative_image_path"]).exists()]
    val_rows = [r for r in _read_csv(val_csv) if (PROJECT_ROOT / r["relative_image_path"]).exists()]
    test_rows = [r for r in _read_csv(test_csv) if (PROJECT_ROOT / r["relative_image_path"]).exists()]

    class_names = sorted({r["scientific_name"] for r in train_rows})
    label_to_idx = {c: i for i, c in enumerate(class_names)}
    species_meta: dict[str, dict[str, str]] = {}
    for r in train_rows:
        species_meta.setdefault(r["scientific_name"], {
            "common_name": r.get("common_name", ""),
            "kingdom": r.get("kingdom", ""),
            "biological_category": r.get("biological_category", ""),
            "species_id": r.get("species_id", ""),
        })

    tf_train = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.65, 1.0)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD),
    ])
    tf_eval = transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD),
    ])

    path_map = ensure_thumb_cache(train_rows + val_rows + test_rows, short_side=max(256, int(img_size * 1.15)))
    train_loader = DataLoader(ManifestImageDataset(train_rows, label_to_idx, tf_train, path_map=path_map), batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(ManifestImageDataset(val_rows, label_to_idx, tf_eval, path_map=path_map), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(ManifestImageDataset(test_rows, label_to_idx, tf_eval, path_map=path_map), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    # Balanced class weights
    counts = Counter(label_to_idx[r["scientific_name"]] for r in train_rows)
    total = sum(counts.values())
    weights = torch.tensor([total / (len(class_names) * max(counts[i], 1)) for i in range(len(class_names))], dtype=torch.float32, device=device)

    model = build_backbone(backbone, len(class_names), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    t0 = time.time()
    best_val_acc = -1.0
    best_state: dict[str, Any] | None = None
    history: list[dict[str, float]] = []

    print(f"[{task_name}] Training {backbone} on {device} | train={len(train_rows)} val={len(val_rows)} test={len(test_rows)} classes={len(class_names)} epochs={epochs}", flush=True)
    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        seen = 0
        ep_t0 = time.time()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * len(y)
            correct += int((logits.argmax(dim=1) == y).sum().item())
            seen += len(y)
        scheduler.step()
        tr_loss = running_loss / max(seen, 1)
        tr_acc = correct / max(seen, 1)

        vy, vp = predict_probs(model, val_loader, device)
        val_acc = float(np.mean(np.argmax(vp, axis=1) == np.asarray(vy)))
        ep_sec = round(time.time() - ep_t0, 1)
        history.append({"epoch": ep, "train_loss": round(tr_loss, 4), "train_acc": round(tr_acc, 4), "val_acc": round(val_acc, 4), "seconds": ep_sec})
        print(f"  Epoch {ep}/{epochs}: loss={tr_loss:.4f} tr_acc={tr_acc*100:.2f}% val_acc={val_acc*100:.2f}% ({ep_sec}s)", flush=True)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_secs = round(time.time() - t0, 1)
    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device)

    ty, tp = predict_probs(model, test_loader, device)
    test_metrics = compute_classification_metrics(ty, tp, class_names, exp_dir, prefix="test")

    # Open-set unknown-species rejection evaluation
    open_set_metrics: dict[str, Any] = {"available": False}
    recommended_thr = 0.65
    if eval_open_set:
        unk_rows = load_unknown_eval_rows(set(class_names), max_unknown=120)
        if unk_rows:
            unk_map = ensure_thumb_cache(unk_rows, short_side=max(256, int(img_size * 1.15)))
            unk_loader = DataLoader(ManifestImageDataset(unk_rows, None, tf_eval, path_map=unk_map), batch_size=batch_size, shuffle=False, num_workers=0)
            _, up = predict_probs(model, unk_loader, device)
            known_msp = np.max(tp, axis=1)
            unk_msp = np.max(up, axis=1)
            open_set_metrics = compute_open_set_metrics(known_msp, unk_msp)
            if open_set_metrics.get("available"):
                recommended_thr = float(open_set_metrics["balanced_threshold"])

    # Save final checkpoint with complete metadata
    ckpt = {
        "task_name": task_name,
        "backbone": backbone,
        "class_names": class_names,
        "species_meta": species_meta,
        "img_size": img_size,
        "norm_mean": NORM_MEAN,
        "norm_std": NORM_STD,
        "best_val_acc": round(best_val_acc, 4),
        "open_set_threshold": recommended_thr,
        "state_dict": best_state,
    }
    torch.save(ckpt, final_model_path)

    full_metrics = {
        "task_name": task_name,
        "backbone": backbone,
        "device": str(device),
        "epochs": epochs,
        "train_seconds": train_secs,
        "best_val_acc": round(best_val_acc, 4),
        "open_set_threshold": recommended_thr,
        "model_path": str(final_model_path.relative_to(PROJECT_ROOT).as_posix()),
        "history": history,
        "test_metrics": test_metrics,
        "open_set_unknown_rejection": open_set_metrics,
    }
    save_metrics_json(full_metrics, exp_dir / "metrics.json")
    write_eval_summary_md(exp_dir, f"Evaluation Report — {task_name}", full_metrics)
    print(f"[{task_name}] DONE in {train_secs}s | TEST Top-1={test_metrics['top1_accuracy']*100:.2f}% Top-3={test_metrics['top3_accuracy']*100:.2f}% Macro-F1={test_metrics['macro_f1']*100:.2f}% | Open-set AUROC={open_set_metrics.get('auroc_known_vs_unknown','n/a')}", flush=True)
    return full_metrics
