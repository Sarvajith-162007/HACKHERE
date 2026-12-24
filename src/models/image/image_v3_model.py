"""Phase 9A — Versioned Dataset V3 Image Model (EfficientNet-B0, Open-CC Only).

Strictly preserves historical models/unified/, models/animals/, models/plants/, and
models/audio/ checkpoints untouched. Saves NEW versioned artifacts under models/image/v3/.

Safeguards enforced:
  - Default licence policy: CC0, CC-BY, CC-BY-SA ONLY (excludes CC-BY-NC* and CDLA-1.0).
  - Excludes unknown_holdout and Ghost Population from known training.
  - Only trains on known taxa with full train + val + test support (>=1 each).
  - Val-only open-set calibration: partitions unknown_holdout taxa into disjoint ood_val
    and ood_test sets by gbif_taxon_key; NEVER tunes thresholds on test or ood_test!
  - Stores L2-normalized class centroids for embedding-space open-set & closest-candidate lookup.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[3]
V3_MAN = ROOT / "datasets" / "dataset_v3" / "metadata" / "expanded" / "manifest_v3_expanded.csv"
OUT_MODEL_DIR = ROOT / "models" / "image" / "v3"
OUT_REP_DIR = ROOT / "reports" / "phase9_model_development"
THUMB_CACHE = ROOT / "experiments" / ".thumb_cache_v3"
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]


def is_open_cc(lic: str) -> bool:
    ll = (lic or "").strip().lower()
    if not ll or "cdla" in ll or "nc" in ll or "nd" in ll:
        return False
    return any(t in ll for t in ("cc0", "public", "cc-by", "mit"))


def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _thumb_path(rel_path: str) -> Path:
    h = hashlib.sha1(rel_path.replace("\\", "/").encode("utf-8")).hexdigest()
    return THUMB_CACHE / h[:2] / f"{h}.jpg"


def ensure_thumbs(rel_paths: list[str], short_side: int = 256) -> dict[str, Path]:
    THUMB_CACHE.mkdir(parents=True, exist_ok=True)
    uniq = sorted(set(rel_paths))
    pmap: dict[str, Path] = {}
    todo: list[tuple[str, Path, Path]] = []
    for rel in uniq:
        tp = _thumb_path(rel)
        pmap[rel] = tp
        if not tp.exists():
            todo.append((rel, ROOT / rel, tp))
    if todo:
        def _mk(item: tuple[str, Path, Path]) -> tuple[str, bool]:
            rel, src, dst = item
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(src) as im:
                    rgb = im.convert("RGB")
                    w, h = rgb.size
                    if min(w, h) > short_side:
                        sc = short_side / float(min(w, h))
                        rgb = rgb.resize((max(1, int(round(w * sc))), max(1, int(round(h * sc)))), Image.Resampling.BILINEAR)
                    tmp = dst.with_suffix(".tmp")
                    rgb.save(tmp, format="JPEG", quality=92)
                    tmp.replace(dst)
                return rel, True
            except Exception:
                return rel, False

        with ThreadPoolExecutor(max_workers=8) as pool:
            for rel, ok in pool.map(_mk, todo):
                if not ok:
                    pmap[rel] = ROOT / rel
    return pmap


class V3ImageNet(nn.Module):
    """EfficientNet-B0 returning both logits and penultimate 1280-D L2-norm embeddings."""

    def __init__(self, num_classes: int, pretrained: bool = True, dropout: float = 0.3) -> None:
        super().__init__()
        w = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        base = models.efficientnet_b0(weights=w)
        self.features = base.features
        self.avgpool = base.avgpool
        self.embed_dim = int(base.classifier[1].in_features)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.embed_dim, num_classes)

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        feat = torch.flatten(self.avgpool(self.features(x)), 1)
        return F.normalize(feat, p=2, dim=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = torch.flatten(self.avgpool(self.features(x)), 1)
        emb = F.normalize(feat, p=2, dim=1)
        logits = self.head(self.drop(feat))
        return logits, emb


class V3ImgDS(Dataset):
    def __init__(self, rows: list[dict[str, str]], label_map: dict[str, int] | None, tf: Any, pmap: dict[str, Path]) -> None:
        self.rows = rows
        self.label_map = label_map
        self.tf = tf
        self.pmap = pmap

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        p = self.pmap.get(r["path"], ROOT / r["path"])
        with Image.open(p) as im:
            x = self.tf(im.convert("RGB"))
        if self.label_map is None:
            return x, -1
        return x, self.label_map[r["gbif_taxon_key"]]


@torch.no_grad()
def infer_loader(model: V3ImageNet, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    ys, probs_l, embs_l = [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits, emb = model(x)
            probs = torch.softmax(logits, dim=1)
        probs_l.append(probs.float().cpu().numpy())
        embs_l.append(emb.float().cpu().numpy())
        ys.extend(int(v) for v in y)
    return (
        np.asarray(ys, dtype=np.int64),
        np.concatenate(probs_l, axis=0) if probs_l else np.zeros((0, 1)),
        np.concatenate(embs_l, axis=0) if embs_l else np.zeros((0, model.embed_dim)),
    )


def _ood_metrics(known_s: np.ndarray, unk_s: np.ndarray, thr: float | None = None) -> dict[str, Any]:
    if len(known_s) == 0 or len(unk_s) == 0:
        return {"available": False}
    y = np.concatenate([np.ones(len(known_s)), np.zeros(len(unk_s))])
    s = np.concatenate([known_s, unk_s])
    auroc = float(roc_auc_score(y, s))
    if thr is None:
        best_thr, best_bal = 0.5, 0.0
        for t in np.linspace(float(s.min()), float(s.max()), 121):
            tpr = float(np.mean(known_s >= t))
            tnr = float(np.mean(unk_s < t))
            bal = 0.5 * (tpr + tnr)
            if bal > best_bal:
                best_bal = bal
                best_thr = float(t)
        thr = best_thr
    tpr = float(np.mean(known_s >= thr))
    tnr = float(np.mean(unk_s < thr))
    thr_95 = float(np.quantile(known_s, 0.05))
    fpr_95 = float(np.mean(unk_s >= thr_95))
    return {
        "available": True,
        "known_count": int(len(known_s)),
        "unknown_count": int(len(unk_s)),
        "auroc": round(auroc, 4),
        "threshold": round(float(thr), 4),
        "known_tpr_at_thr": round(tpr, 4),
        "unknown_tnr_at_thr": round(tnr, 4),
        "balanced_acc_at_thr": round(0.5 * (tpr + tnr), 4),
        "fpr_at_95pct_known_tpr": round(fpr_95, 4),
    }


def train_v3_image_model(epochs: int = 10, batch_size: int = 32, lr: float = 3e-4, seed: int = 42) -> dict[str, Any]:
    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUT_REP_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(V3_MAN, dtype=str, keep_default_na=False)
    imgs = df[(df["modality"] == "image") & (df["licence"].apply(is_open_cc))].copy()
    imgs = imgs[imgs["path"].apply(lambda p: (ROOT / p).exists())]

    # Known taxa with full train/val/test support
    known_pool = imgs[imgs["split"].isin(["train", "val", "test"])]
    g = known_pool.groupby("gbif_taxon_key")["split"].value_counts().unstack(fill_value=0)
    for c in ("train", "val", "test"):
        if c not in g.columns:
            g[c] = 0
    eligible_keys = sorted(g[(g["train"] > 0) & (g["val"] > 0) & (g["test"] > 0)].index.tolist())
    elig_set = set(eligible_keys)

    train_rows = known_pool[(known_pool["split"] == "train") & (known_pool["gbif_taxon_key"].isin(elig_set))].to_dict("records")
    val_rows = known_pool[(known_pool["split"] == "val") & (known_pool["gbif_taxon_key"].isin(elig_set))].to_dict("records")
    test_rows = known_pool[(known_pool["split"] == "test") & (known_pool["gbif_taxon_key"].isin(elig_set))].to_dict("records")

    # Partition unknown_holdout into disjoint ood_val (~35% taxa) and ood_test (~65% taxa)!
    hold_pool = imgs[imgs["split"] == "unknown_holdout"]
    hold_keys = sorted(set(hold_pool["gbif_taxon_key"]))
    rng = random.Random(seed)
    rng.shuffle(hold_keys)
    n_ood_val = max(1, int(round(0.35 * len(hold_keys))))
    ood_val_keys = set(hold_keys[:n_ood_val])
    ood_test_keys = set(hold_keys[n_ood_val:])
    ood_val_rows = hold_pool[hold_pool["gbif_taxon_key"].isin(ood_val_keys)].to_dict("records")
    ood_test_rows = hold_pool[hold_pool["gbif_taxon_key"].isin(ood_test_keys)].to_dict("records")

    # Close-relative mask (shared genus with known taxa!)
    label_map = {k: i for i, k in enumerate(eligible_keys)}
    class_meta: dict[str, dict[str, str]] = {}
    for r in train_rows:
        class_meta.setdefault(r["gbif_taxon_key"], {
            "scientific_name": r["scientific_name"],
            "common_name": r["common_name"],
            "group": r["group"],
            "gbif_taxon_key": r["gbif_taxon_key"],
        })
    known_genera = {v["scientific_name"].split()[0] for v in class_meta.values() if " " in v["scientific_name"]}
    close_rel_ood_test = [r for r in ood_test_rows if r["scientific_name"].split()[0] in known_genera]

    tf_tr = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.65, 1.0)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.04),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD),
    ])
    tf_ev = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD),
    ])

    all_rels = [r["path"] for r in (train_rows + val_rows + test_rows + ood_val_rows + ood_test_rows)]
    pmap = ensure_thumbs(all_rels, short_side=256)

    pin = device.type == "cuda"
    tr_dl = DataLoader(V3ImgDS(train_rows, label_map, tf_tr, pmap), batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=pin)
    tr_eval_dl = DataLoader(V3ImgDS(train_rows, label_map, tf_ev, pmap), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)
    va_dl = DataLoader(V3ImgDS(val_rows, label_map, tf_ev, pmap), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)
    te_dl = DataLoader(V3ImgDS(test_rows, label_map, tf_ev, pmap), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)
    ov_dl = DataLoader(V3ImgDS(ood_val_rows, None, tf_ev, pmap), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)
    ot_dl = DataLoader(V3ImgDS(ood_test_rows, None, tf_ev, pmap), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)

    cnt = Counter(label_map[r["gbif_taxon_key"]] for r in train_rows)
    tot = sum(cnt.values())
    cls_w = torch.tensor([tot / (len(eligible_keys) * max(cnt[i], 1)) for i in range(len(eligible_keys))], dtype=torch.float32, device=device)

    model = V3ImageNet(len(eligible_keys), pretrained=True).to(device)
    crit = nn.CrossEntropyLoss(weight=cls_w, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=pin)

    print(f"[IMAGE V3] EfficientNet-B0 on {device} | classes={len(eligible_keys)} | train={len(train_rows)} val={len(val_rows)} test={len(test_rows)} ood_val={len(ood_val_rows)} ({len(ood_val_keys)} taxa) ood_test={len(ood_test_rows)} ({len(ood_test_keys)} taxa)", flush=True)
    t0 = time.time()
    best_val = -1.0
    best_state = None
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        lsum, corr, seen = 0.0, 0, 0
        et0 = time.time()
        for x, y in tr_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=pin):
                logits, _ = model(x)
                loss = crit(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            lsum += float(loss.item()) * len(y)
            corr += int((logits.argmax(dim=1) == y).sum().item())
            seen += len(y)
        sched.step()
        vy, vp, _ = infer_loader(model, va_dl, device)
        vacc = float(np.mean(np.argmax(vp, axis=1) == vy))
        esec = round(time.time() - et0, 1)
        history.append({"epoch": ep, "train_loss": round(lsum / max(seen, 1), 4), "train_acc": round(corr / max(seen, 1), 4), "val_acc": round(vacc, 4), "sec": esec})
        print(f"  Ep {ep}/{epochs}: loss={lsum/max(seen,1):.4f} tr={corr/max(seen,1)*100:.2f}% val={vacc*100:.2f}% ({esec}s)", flush=True)
        if vacc >= best_val:
            best_val = vacc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_secs = round(time.time() - t0, 1)
    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device).eval()

    # Compute L2-normalized class centroids from TRAIN embeddings only!
    try_y, _, tr_emb = infer_loader(model, tr_eval_dl, device)
    centroids = np.zeros((len(eligible_keys), model.embed_dim), dtype=np.float32)
    for ci in range(len(eligible_keys)):
        embs = tr_emb[try_y == ci]
        if len(embs) > 0:
            cvec = embs.mean(axis=0)
            centroids[ci] = cvec / (np.linalg.norm(cvec) + 1e-8)

    # Evaluate Val, Test, OOD-Val, OOD-Test
    vy, vp, ve = infer_loader(model, va_dl, device)
    ty, tp, te = infer_loader(model, te_dl, device)
    _, ovp, ove = infer_loader(model, ov_dl, device)
    _, otp, ote = infer_loader(model, ot_dl, device)

    # Known classification metrics on TEST
    from sklearn.metrics import accuracy_score, f1_score, classification_report
    t_pred = np.argmax(tp, axis=1)
    top1 = float(accuracy_score(ty, t_pred))
    top3_idx = np.argsort(tp, axis=1)[:, -min(3, tp.shape[1]):]
    top3 = float(np.mean([yt in top3_idx[i] for i, yt in enumerate(ty)]))
    macro_f1 = float(f1_score(ty, t_pred, average="macro", zero_division=0))
    wt_f1 = float(f1_score(ty, t_pred, average="weighted", zero_division=0))

    # Val-only open-set calibration (ZERO test leakage!)
    v_msp = np.max(vp, axis=1)
    t_msp = np.max(tp, axis=1)
    ov_msp = np.max(ovp, axis=1)
    ot_msp = np.max(otp, axis=1)

    v_cos = np.max(ve @ centroids.T, axis=1)
    t_cos = np.max(te @ centroids.T, axis=1)
    ov_cos = np.max(ove @ centroids.T, axis=1)
    ot_cos = np.max(ote @ centroids.T, axis=1)

    # Dual combined score calibrated ONLY on val + ood_val!
    v_dual = 0.5 * v_msp + 0.5 * np.clip(v_cos, 0.0, 1.0)
    t_dual = 0.5 * t_msp + 0.5 * np.clip(t_cos, 0.0, 1.0)
    ov_dual = 0.5 * ov_msp + 0.5 * np.clip(ov_cos, 0.0, 1.0)
    ot_dual = 0.5 * ot_msp + 0.5 * np.clip(ot_cos, 0.0, 1.0)

    cal_msp = _ood_metrics(v_msp, ov_msp)
    cal_cos = _ood_metrics(v_cos, ov_cos)
    cal_dual = _ood_metrics(v_dual, ov_dual)

    eval_msp = _ood_metrics(t_msp, ot_msp, thr=cal_msp["threshold"])
    eval_cos = _ood_metrics(t_cos, ot_cos, thr=cal_cos["threshold"])
    eval_dual = _ood_metrics(t_dual, ot_dual, thr=cal_dual["threshold"])

    # Close-relative (shared genus) OOD test subset!
    cr_mask = np.asarray([r["scientific_name"].split()[0] in known_genera for r in ood_test_rows], dtype=bool)
    cr_eval = _ood_metrics(t_dual, ot_dual[cr_mask], thr=cal_dual["threshold"]) if cr_mask.any() else {"available": False}

    # Per-class report CSV
    rep_d = classification_report(ty, t_pred, labels=list(range(len(eligible_keys))), target_names=[class_meta[k]["scientific_name"] for k in eligible_keys], output_dict=True, zero_division=0)
    pc_rows = []
    for k in eligible_keys:
        sci = class_meta[k]["scientific_name"]
        rd = rep_d.get(sci, {})
        pc_rows.append({
            "gbif_taxon_key": k, "scientific_name": sci, "common_name": class_meta[k]["common_name"],
            "group": class_meta[k]["group"], "precision": round(float(rd.get("precision", 0.0)), 4),
            "recall": round(float(rd.get("recall", 0.0)), 4), "f1": round(float(rd.get("f1-score", 0.0)), 4),
            "support": int(rd.get("support", 0)),
        })
    pd.DataFrame(pc_rows).to_csv(OUT_MODEL_DIR / "test_per_class_metrics.csv", index=False)

    # Save versioned V3 checkpoint!
    ckpt_path = OUT_MODEL_DIR / "efficientnet_b0_v3_best.pt"
    torch.save({
        "model_id": "image_v3_efficientnet_b0",
        "version": "3.0.0",
        "backbone": "efficientnet_b0",
        "class_keys": eligible_keys,
        "class_meta": class_meta,
        "img_size": 224,
        "norm_mean": NORM_MEAN,
        "norm_std": NORM_STD,
        "embed_dim": model.embed_dim,
        "centroids": torch.from_numpy(centroids),
        "val_calibrated_msp_threshold": cal_msp["threshold"],
        "val_calibrated_cos_threshold": cal_cos["threshold"],
        "val_calibrated_dual_threshold": cal_dual["threshold"],
        "min_candidate_cosine": round(float(np.quantile(ov_cos, 0.50)), 4),
        "best_val_acc": round(best_val, 4),
        "ood_val_keys": sorted(ood_val_keys),
        "ood_test_keys": sorted(ood_test_keys),
        "state_dict": best_state,
    }, ckpt_path)
    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    metrics = {
        "model_id": "image_v3_efficientnet_b0",
        "version": "3.0.0",
        "checkpoint": str(ckpt_path.relative_to(ROOT).as_posix()),
        "checkpoint_sha256": sha,
        "checkpoint_bytes": ckpt_path.stat().st_size,
        "device": str(device),
        "epochs": epochs,
        "train_seconds": train_secs,
        "licence_policy": "CC0/CC-BY/CC-BY-SA ONLY (CC-BY-NC*, CDLA-1.0, unknown_holdout, Ghost Population EXCLUDED)",
        "num_classes": len(eligible_keys),
        "splits": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows), "ood_val": len(ood_val_rows), "ood_test": len(ood_test_rows), "ood_val_taxa": len(ood_val_keys), "ood_test_taxa": len(ood_test_keys)},
        "best_val_acc": round(best_val, 4),
        "test_top1": round(top1, 4),
        "test_top3": round(top3, 4),
        "test_macro_f1": round(macro_f1, 4),
        "test_weighted_f1": round(wt_f1, 4),
        "ood_val_calibration": {"msp": cal_msp, "cosine": cal_cos, "dual": cal_dual},
        "ood_test_blind_eval": {"msp": eval_msp, "cosine": eval_cos, "dual": eval_dual, "close_relative_dual": cr_eval},
        "history": history,
    }
    (OUT_MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[IMAGE V3 DONE] {train_secs}s | TEST Top-1={top1*100:.2f}% Top-3={top3*100:.2f}% Macro-F1={macro_f1*100:.2f}% | OOD-TEST AUROC msp={eval_msp['auroc']} cos={eval_cos['auroc']} dual={eval_dual['auroc']} | close_rel_dual={cr_eval.get('auroc','n/a')}", flush=True)
    return metrics


if __name__ == "__main__":
    train_v3_image_model()
