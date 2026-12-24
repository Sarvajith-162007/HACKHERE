"""Frozen DINOv2 (vit_small) visual embedding & lightweight classifier baseline.

Phase B of Stage 2:
- Uses Stage 1 grouped split manifests (``datasets/splits/{kingdom}_{train,validation,test}.csv``).
- Extracts frozen 384-dim DINOv2 (``vit_small_patch14_dinov2.lvd142m``) embeddings
  using conservative GPU batching (default 16) with FP16 autocast on CUDA.
- Persists embeddings & provenance (``image_id``, ``species_id``, ``group_id``) to
  ``datasets/processed/embeddings/``.
- Selects lightweight linear classifier hyperparameters on ``validation``.
- Evaluates once on the held-out ``test`` set and saves reproducible checkpoints & reports.
"""

from __future__ import annotations

import csv
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from torch.utils.data import DataLoader, Dataset

from src.evaluation.classification_metrics import compute_classification_metrics
from src.evaluation.evaluation_report import save_evaluation_report
from src.utils.logging_config import get_logger
from src.utils.path_manager import PathManager

logger = get_logger("training.dinov2_baseline")

DEFAULT_MODEL_NAME = "vit_small_patch14_dinov2.lvd142m"
DEFAULT_IMAGE_SIZE = 224
DEFAULT_BATCH_SIZE = 16


class SplitImageDataset(Dataset):
    """Dataset reading images from a Stage 1 split CSV manifest."""

    def __init__(self, root: Path, rows: list[dict[str, str]], transform: Any) -> None:
        self.root = Path(root)
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.rows[idx]
        img_path = self.root / row["relative_image_path"]
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            tensor = self.transform(rgb)
        return tensor, idx


def load_split_rows(split_csv: Path) -> list[dict[str, str]]:
    with Path(split_csv).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def extract_dinov2_embeddings(
    root: Path,
    rows: list[dict[str, str]],
    model: torch.nn.Module,
    transform: Any,
    device: torch.device,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = 0,
) -> dict[str, Any]:
    """Extract L2-normalized frozen DINOv2 embeddings and timing/VRAM stats."""
    dataset = SplitImageDataset(root, rows, transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    all_embs: list[np.ndarray] = []
    use_amp = device.type == "cuda"

    model.eval()
    with torch.no_grad():
        for batch_tensors, _ in loader:
            batch_tensors = batch_tensors.to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    feats = model(batch_tensors)
            else:
                feats = model(batch_tensors)
            all_embs.append(feats.float().cpu().numpy())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
    else:
        peak_vram_mb = 0.0

    elapsed_s = round(time.perf_counter() - t0, 3)
    embs = np.vstack(all_embs) if all_embs else np.zeros((0, 384), dtype=np.float32)
    embs = normalize(embs, norm="l2", axis=1).astype(np.float32)

    return {
        "embeddings": embs,
        "image_ids": np.array([r["image_id"] for r in rows]),
        "species_ids": np.array([r["species_id"] for r in rows]),
        "original_image_ids": np.array([r.get("original_image_id", "") for r in rows]),
        "group_ids": np.array([r.get("group_id", "") for r in rows]),
        "elapsed_seconds": elapsed_s,
        "peak_vram_mb": peak_vram_mb,
    }


def train_and_evaluate_classifier(
    train_emb: np.ndarray,
    train_species: np.ndarray,
    val_emb: np.ndarray,
    val_species: np.ndarray,
    test_emb: np.ndarray,
    test_species: np.ndarray,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Select LogisticRegression hyperparameters on validation; evaluate once on test."""
    class_names = sorted(set(train_species.tolist()))
    cls_to_idx = {c: i for i, c in enumerate(class_names)}

    y_train = np.array([cls_to_idx[s] for s in train_species], dtype=np.int64)
    y_val = np.array([cls_to_idx[s] for s in val_species], dtype=np.int64)
    y_test = np.array([cls_to_idx[s] for s in test_species], dtype=np.int64)

    candidates = [
        {"C": c, "class_weight": cw}
        for c in (0.1, 1.0, 5.0, 10.0, 25.0)
        for cw in (None, "balanced")
    ]

    best_clf: LogisticRegression | None = None
    best_cfg: dict[str, Any] = {}
    best_val_metrics: dict[str, Any] = {}
    best_score = (-1.0, -1.0)
    search_results: list[dict[str, Any]] = []

    for cfg in candidates:
        clf = LogisticRegression(
            C=cfg["C"],
            class_weight=cfg["class_weight"],
            max_iter=1000,
            random_state=random_seed,
        )
        clf.fit(train_emb, y_train)
        val_pred = clf.predict(val_emb)
        val_prob = clf.predict_proba(val_emb)
        val_m = compute_classification_metrics(y_val, val_pred, class_names=class_names, y_prob=val_prob)
        score = (val_m["macro_f1"], val_m["accuracy"])
        search_results.append(
            {
                "C": cfg["C"],
                "class_weight": str(cfg["class_weight"]),
                "val_accuracy": val_m["accuracy"],
                "val_macro_f1": val_m["macro_f1"],
            }
        )
        if score > best_score:
            best_score = score
            best_clf = clf
            best_cfg = cfg
            best_val_metrics = val_m

    assert best_clf is not None
    test_pred = best_clf.predict(test_emb)
    test_prob = best_clf.predict_proba(test_emb)
    test_metrics = compute_classification_metrics(y_test, test_pred, class_names=class_names, y_prob=test_prob)

    return {
        "classifier": best_clf,
        "class_names": class_names,
        "best_hyperparams": {"C": best_cfg["C"], "class_weight": best_cfg["class_weight"]},
        "validation_search": search_results,
        "validation_metrics": best_val_metrics,
        "test_metrics": test_metrics,
    }


def run_dinov2_kingdom_baseline(
    kingdom: str,
    root_dir: str | Path | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    image_size: int = DEFAULT_IMAGE_SIZE,
    model_name: str = DEFAULT_MODEL_NAME,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Run full frozen DINOv2 extraction, validation selection, and test evaluation."""
    if kingdom not in ("animals", "plants"):
        raise ValueError(f"Unsupported kingdom: {kingdom}")

    pm = PathManager.from_root(root_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = timm.create_model(
        model_name,
        pretrained=True,
        num_classes=0,
        img_size=image_size,
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    data_cfg = timm.data.resolve_model_data_config(model)
    data_cfg["input_size"] = (3, image_size, image_size)
    transform = timm.data.create_transform(**data_cfg, is_training=False)

    emb_dir = pm.processed_dir / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)

    split_data: dict[str, dict[str, Any]] = {}
    for split_name in ("train", "validation", "test"):
        rows = load_split_rows(pm.split_csv(kingdom, split_name))
        out = extract_dinov2_embeddings(
            root=pm.root,
            rows=rows,
            model=model,
            transform=transform,
            device=device,
            batch_size=batch_size,
        )
        npz_path = emb_dir / f"dinov2_vits14_{kingdom}_{split_name}.npz"
        np.savez_compressed(
            npz_path,
            embeddings=out["embeddings"],
            image_ids=out["image_ids"],
            species_ids=out["species_ids"],
            original_image_ids=out["original_image_ids"],
            group_ids=out["group_ids"],
        )
        split_data[split_name] = out

    clf_res = train_and_evaluate_classifier(
        train_emb=split_data["train"]["embeddings"],
        train_species=split_data["train"]["species_ids"],
        val_emb=split_data["validation"]["embeddings"],
        val_species=split_data["validation"]["species_ids"],
        test_emb=split_data["test"]["embeddings"],
        test_species=split_data["test"]["species_ids"],
        random_seed=random_seed,
    )

    pm.models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = pm.models_dir / f"dinov2_vits14_{kingdom}_classifier.pkl"
    with ckpt_path.open("wb") as fh:
        pickle.dump(
            {
                "model_name": model_name,
                "image_size": image_size,
                "embedding_dim": int(split_data["train"]["embeddings"].shape[1]),
                "class_names": clf_res["class_names"],
                "best_hyperparams": clf_res["best_hyperparams"],
                "classifier": clf_res["classifier"],
            },
            fh,
        )

    report: dict[str, Any] = {
        "kingdom": kingdom,
        "backbone": model_name,
        "image_size": image_size,
        "embedding_dim": int(split_data["train"]["embeddings"].shape[1]),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "batch_size": batch_size,
        "extraction_stats": {
            split_name: {
                "num_images": int(len(split_data[split_name]["embeddings"])),
                "elapsed_seconds": split_data[split_name]["elapsed_seconds"],
                "peak_vram_mb": split_data[split_name]["peak_vram_mb"],
            }
            for split_name in ("train", "validation", "test")
        },
        "best_hyperparams": clf_res["best_hyperparams"],
        "validation_search": clf_res["validation_search"],
        "validation_metrics": clf_res["validation_metrics"],
        "test_metrics": clf_res["test_metrics"],
        "checkpoint_path": pm.relative_posix(ckpt_path),
    }

    save_evaluation_report(
        report,
        json_path=pm.reports_dir / f"dinov2_{kingdom}_eval_report.json",
        md_path=pm.reports_dir / f"dinov2_{kingdom}_eval_report.md",
        title=f"DINOv2 (vit_small) Baseline Evaluation — {kingdom.title()}",
    )
    return report
