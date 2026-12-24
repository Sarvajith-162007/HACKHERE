"""Phase 9D — Controlled Image V3.1 Trainer (EfficientNet-B0, Open-CC Only).

Strictly preserves models/image/v3/efficientnet_b0_v3_best.pt and all historical
checkpoints untouched. Saves NEW artifacts exclusively under models/image/v3_1/.

Exact controlled improvements over V3:
  1. Dampened sqrt inverse-frequency class weights from TRAIN ONLY, capped to [0.5, 4.0].
     Explicitly flags Cylindroiulus punctatus (train=1) as insufficiently represented.
  2. 2-stage freeze/unfreeze with differential LR:
     - Stage 1 (Ep 1-2): freeze features, head lr=1e-3, wd=1e-2
     - Stage 2 (Ep 3-18): unfreeze features, backbone lr=1e-4, head lr=5e-4, wd=1e-2, cosine
  3. Regularization: dropout=0.4, label_smoothing=0.10.
  4. Biologically safe augmentation: RRC(0.60,1.0), HFlip, CJ(0.15,0.15,0.15,0.02),
     Rot(15), RandomErasing(p=0.15, scale=(0.02,0.12)).
  5. Every-epoch train_loss, val_loss, train_acc, val_acc + val_loss early stopping (patience=5).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from torchvision import transforms

from src.models.image.image_v3_model import (
    NORM_MEAN,
    NORM_STD,
    ROOT,
    V3_MAN,
    V3ImgDS,
    V3ImageNet,
    _ood_metrics,
    ensure_thumbs,
    infer_loader,
    is_open_cc,
    seed_all,
)

V3_CKPT = ROOT / "models" / "image" / "v3" / "efficientnet_b0_v3_best.pt"
OUT_DIR = ROOT / "models" / "image" / "v3_1"


def compute_capped_sqrt_weights(train_indices: list[int], num_classes: int, lo: float = 0.5, hi: float = 4.0) -> tuple[np.ndarray, float]:
    """Compute dampened sqrt inverse-freq weights strictly from TRAINING counts, capped to [lo, hi]."""
    cnt = Counter(train_indices)
    raw = np.array([1.0 / math.sqrt(max(cnt[i], 1)) for i in range(num_classes)], dtype=np.float32)
    raw = raw / (raw.mean() + 1e-12)
    capped = np.clip(raw, lo, hi)
    ratio = float(capped.max() / max(capped.min(), 1e-8))
    return capped, round(ratio, 3)


@torch.no_grad()
def eval_loss_and_probs(
    model: V3ImageNet,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    lsum, seen = 0.0, 0
    ys, ps, es = [], [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits, emb = model(x)
            loss = criterion(logits, y)
            probs = torch.softmax(logits, dim=1)
        lsum += float(loss.item()) * len(y)
        seen += len(y)
        ys.extend(int(v) for v in y.cpu().numpy())
        ps.append(probs.float().cpu().numpy())
        es.append(emb.float().cpu().numpy())
    return (
        lsum / max(seen, 1),
        np.asarray(ys, dtype=np.int64),
        np.concatenate(ps, axis=0) if ps else np.zeros((0, 1)),
        np.concatenate(es, axis=0) if es else np.zeros((0, model.embed_dim)),
    )


def train_v3_1(seed: int = 42, batch_size: int = 32, max_epochs: int = 18, stage1_epochs: int = 2, patience: int = 5) -> dict[str, Any]:
    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load exact class list & disjoint ood_val / ood_test keys from frozen V3 checkpoint (READ-ONLY!)
    v3_ckpt = torch.load(V3_CKPT, map_location="cpu", weights_only=False)
    eligible_keys: list[str] = list(v3_ckpt["class_keys"])
    elig_set = set(eligible_keys)
    ood_val_keys = set(v3_ckpt["ood_val_keys"])
    ood_test_keys = set(v3_ckpt["ood_test_keys"])
    v3_frozen_dual_thr = float(v3_ckpt["val_calibrated_dual_threshold"])

    df = pd.read_csv(V3_MAN, dtype=str, keep_default_na=False)
    imgs = df[(df["modality"] == "image") & (df["licence"].apply(is_open_cc))].copy()
    imgs = imgs[imgs["path"].apply(lambda p: (ROOT / p).exists())]

    train_rows = imgs[(imgs["split"] == "train") & (imgs["gbif_taxon_key"].isin(elig_set))].to_dict("records")
    val_rows = imgs[(imgs["split"] == "val") & (imgs["gbif_taxon_key"].isin(elig_set))].to_dict("records")
    test_rows = imgs[(imgs["split"] == "test") & (imgs["gbif_taxon_key"].isin(elig_set))].to_dict("records")
    ood_val_rows = imgs[(imgs["split"] == "unknown_holdout") & (imgs["gbif_taxon_key"].isin(ood_val_keys))].to_dict("records")
    ood_test_rows = imgs[(imgs["split"] == "unknown_holdout") & (imgs["gbif_taxon_key"].isin(ood_test_keys))].to_dict("records")

    label_map = {k: i for i, k in enumerate(eligible_keys)}
    class_meta: dict[str, dict[str, str]] = {}
    for r in train_rows:
        class_meta.setdefault(r["gbif_taxon_key"], {
            "scientific_name": r["scientific_name"],
            "common_name": r["common_name"],
            "group": r["group"],
            "gbif_taxon_key": r["gbif_taxon_key"],
        })

    # Explicitly flag insufficiently represented classes (train < 5)
    tr_cnt_by_key = Counter(r["gbif_taxon_key"] for r in train_rows)
    underrep_flags = [
        {"gbif_taxon_key": k, "scientific_name": class_meta[k]["scientific_name"], "train_count": int(tr_cnt_by_key[k])}
        for k in eligible_keys if tr_cnt_by_key[k] < 5
    ]

    # Train-only dampened sqrt class weights capped to [0.5, 4.0]
    w_np, w_ratio = compute_capped_sqrt_weights([label_map[r["gbif_taxon_key"]] for r in train_rows], len(eligible_keys), lo=0.5, hi=4.0)
    cls_w = torch.tensor(w_np, dtype=torch.float32, device=device)

    tf_tr = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.60, 1.0)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
    ])
    tf_ev = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD),
    ])

    pmap = ensure_thumbs([r["path"] for r in (train_rows + val_rows + test_rows + ood_val_rows + ood_test_rows)], short_side=256)
    pin = device.type == "cuda"
    tr_dl = DataLoader(V3ImgDS(train_rows, label_map, tf_tr, pmap), batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=pin)
    tr_eval_dl = DataLoader(V3ImgDS(train_rows, label_map, tf_ev, pmap), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)
    va_dl = DataLoader(V3ImgDS(val_rows, label_map, tf_ev, pmap), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)
    te_dl = DataLoader(V3ImgDS(test_rows, label_map, tf_ev, pmap), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)
    ov_dl = DataLoader(V3ImgDS(ood_val_rows, None, tf_ev, pmap), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)
    ot_dl = DataLoader(V3ImgDS(ood_test_rows, None, tf_ev, pmap), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)

    cfg = {
        "model_id": "image_v3_1_efficientnet_b0",
        "version": "3.1.0",
        "seed": seed,
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "stage1_freeze_epochs": stage1_epochs,
        "stage1_head_lr": 1e-3,
        "stage2_backbone_lr": 1e-4,
        "stage2_head_lr": 5e-4,
        "weight_decay": 1e-2,
        "dropout": 0.4,
        "label_smoothing": 0.10,
        "class_weighting": "dampened_sqrt_capped_[0.5,4.0]_train_only",
        "class_weight_max_min_ratio": w_ratio,
        "early_stopping_metric": "val_loss",
        "early_stopping_patience": patience,
        "underrepresented_classes_train_lt_5": underrep_flags,
    }
    (OUT_DIR / "training_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    model = V3ImageNet(len(eligible_keys), pretrained=True, dropout=0.4).to(device)
    crit_tr = nn.CrossEntropyLoss(weight=cls_w, label_smoothing=0.10)
    # Use unweighted CE with same label_smoothing for clean val_loss tracking!
    crit_val = nn.CrossEntropyLoss(label_smoothing=0.10)
    scaler = torch.amp.GradScaler("cuda", enabled=pin)

    # Stage 1 optimizer (backbone frozen)
    for p in model.features.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW(model.head.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = None

    print(f"[IMAGE V3.1] {device} | classes={len(eligible_keys)} | w_ratio={w_ratio}x | tr={len(train_rows)} va={len(val_rows)} te={len(test_rows)} | underrep={underrep_flags}", flush=True)
    t0 = time.time()
    best_val_loss = float("inf")
    best_ep = 0
    best_state = None
    no_imp = 0
    history: list[dict[str, Any]] = []

    for ep in range(1, max_epochs + 1):
        if ep == stage1_epochs + 1:
            for p in model.features.parameters():
                p.requires_grad = True
            opt = torch.optim.AdamW([
                {"params": model.features.parameters(), "lr": 1e-4},
                {"params": model.head.parameters(), "lr": 5e-4},
            ], weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, max_epochs - stage1_epochs))
            print(f"  >> Stage 2: unfroze backbone (backbone_lr=1e-4, head_lr=5e-4, cosine)", flush=True)

        et0 = time.time()
        model.train()
        lsum, corr, seen = 0.0, 0, 0
        for x, y in tr_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=pin):
                logits, _ = model(x)
                loss = crit_tr(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            lsum += float(loss.item()) * len(y)
            corr += int((logits.argmax(dim=1) == y).sum().item())
            seen += len(y)
        if sched is not None:
            sched.step()

        tr_loss = lsum / max(seen, 1)
        tr_acc = corr / max(seen, 1)
        va_loss, vy, vp, _ = eval_loss_and_probs(model, va_dl, crit_val, device)
        va_acc = float(np.mean(np.argmax(vp, axis=1) == vy))
        esec = round(time.time() - et0, 1)
        row = {
            "epoch": ep, "stage": 1 if ep <= stage1_epochs else 2,
            "train_loss": round(tr_loss, 4), "val_loss": round(va_loss, 4),
            "train_acc": round(tr_acc, 4), "val_acc": round(va_acc, 4),
            "acc_gap": round(tr_acc - va_acc, 4), "loss_gap": round(va_loss - tr_loss, 4),
            "seconds": esec,
        }
        history.append(row)
        print(f"  Ep {ep:2d}/{max_epochs} (S{row['stage']}): tr_loss={tr_loss:.4f} va_loss={va_loss:.4f} | tr_acc={tr_acc*100:.2f}% va_acc={va_acc*100:.2f}% | gap={row['acc_gap']*100:+.2f}pp ({esec}s)", flush=True)

        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            best_ep = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if ep > stage1_epochs and no_imp >= patience:
                print(f"  >> Early stopping triggered at Ep {ep} (best val_loss={best_val_loss:.4f} @ Ep {best_ep})", flush=True)
                break

    train_secs = round(time.time() - t0, 1)
    assert best_state is not None
    pd.DataFrame(history).to_csv(OUT_DIR / "training_history.csv", index=False)

    model.load_state_dict(best_state)
    model.to(device).eval()

    # Compute L2-normalized class centroids strictly from TRAIN embeddings
    try_y, _, tr_emb = infer_loader(model, tr_eval_dl, device)
    centroids = np.zeros((len(eligible_keys), model.embed_dim), dtype=np.float32)
    for ci in range(len(eligible_keys)):
        embs = tr_emb[try_y == ci]
        if len(embs) > 0:
            cvec = embs.mean(axis=0)
            centroids[ci] = cvec / (np.linalg.norm(cvec) + 1e-8)

    # Evaluate Val, Test, OOD-Val, OOD-Test
    va_loss_b, vy, vp, ve = eval_loss_and_probs(model, va_dl, crit_val, device)
    ty, tp, te = infer_loader(model, te_dl, device)
    _, ovp, ove = infer_loader(model, ov_dl, device)
    _, otp, ote = infer_loader(model, ot_dl, device)

    t_pred = np.argmax(tp, axis=1)
    top1 = float(accuracy_score(ty, t_pred))
    top3_idx = np.argsort(tp, axis=1)[:, -min(3, tp.shape[1]):]
    top3 = float(np.mean([yt in top3_idx[i] for i, yt in enumerate(ty)]))
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(ty, t_pred, average="macro", zero_division=0)
    _, _, f1_wt, _ = precision_recall_fscore_support(ty, t_pred, average="weighted", zero_division=0)
    best_val_acc = float(np.mean(np.argmax(vp, axis=1) == vy))

    # Val-only OOD calibration (ZERO test leakage!) + comparison at V3's frozen 0.5889!
    v_msp, t_msp = np.max(vp, axis=1), np.max(tp, axis=1)
    ov_msp, ot_msp = np.max(ovp, axis=1), np.max(otp, axis=1)
    v_cos, t_cos = np.max(ve @ centroids.T, axis=1), np.max(te @ centroids.T, axis=1)
    ov_cos, ot_cos = np.max(ove @ centroids.T, axis=1), np.max(ote @ centroids.T, axis=1)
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
    eval_dual_v3thr = _ood_metrics(t_dual, ot_dual, thr=v3_frozen_dual_thr)

    yb_ood = np.concatenate([np.ones(len(t_dual)), np.zeros(len(ot_dual))])
    dual_pr_auc = float(average_precision_score(yb_ood, np.concatenate([t_dual, ot_dual])))
    cos_pr_auc = float(average_precision_score(yb_ood, np.concatenate([t_cos, ot_cos])))

    known_genera = {v["scientific_name"].split()[0] for v in class_meta.values() if " " in v["scientific_name"]}
    cr_mask = np.asarray([r["scientific_name"].split()[0] in known_genera for r in ood_test_rows], dtype=bool)
    cr_eval = _ood_metrics(t_dual, ot_dual[cr_mask], thr=cal_dual["threshold"]) if cr_mask.any() else {"available": False}
    cr_pr_auc = float(average_precision_score(np.concatenate([np.ones(len(t_dual)), np.zeros(int(cr_mask.sum()))]), np.concatenate([t_dual, ot_dual[cr_mask]]))) if cr_mask.any() else 0.0

    # Per-class CSV
    rep_d = classification_report(ty, t_pred, labels=list(range(len(eligible_keys))), target_names=[class_meta[k]["scientific_name"] for k in eligible_keys], output_dict=True, zero_division=0)
    pc_rows = []
    for k in eligible_keys:
        sci = class_meta[k]["scientific_name"]
        rd = rep_d.get(sci, {})
        pc_rows.append({
            "gbif_taxon_key": k, "scientific_name": sci, "common_name": class_meta[k]["common_name"],
            "group": class_meta[k]["group"], "train_count": int(tr_cnt_by_key[k]),
            "insufficiently_represented": tr_cnt_by_key[k] < 5,
            "precision": round(float(rd.get("precision", 0.0)), 4),
            "recall": round(float(rd.get("recall", 0.0)), 4),
            "f1": round(float(rd.get("f1-score", 0.0)), 4),
            "support": int(rd.get("support", 0)),
        })
    pd.DataFrame(pc_rows).to_csv(OUT_DIR / "test_per_class_metrics.csv", index=False)

    # Save versioned V3.1 checkpoint!
    ckpt_path = OUT_DIR / "efficientnet_b0_v3_1_best.pt"
    torch.save({
        "model_id": "image_v3_1_efficientnet_b0",
        "version": "3.1.0",
        "backbone": "efficientnet_b0",
        "dropout": 0.4,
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
        "best_epoch": best_ep,
        "best_val_loss": round(best_val_loss, 4),
        "best_val_acc": round(best_val_acc, 4),
        "ood_val_keys": sorted(ood_val_keys),
        "ood_test_keys": sorted(ood_test_keys),
        "underrepresented_classes_train_lt_5": underrep_flags,
        "state_dict": best_state,
    }, ckpt_path)
    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    best_row = history[best_ep - 1]
    metrics = {
        "model_id": "image_v3_1_efficientnet_b0",
        "version": "3.1.0",
        "checkpoint": str(ckpt_path.relative_to(ROOT).as_posix()),
        "checkpoint_sha256": sha,
        "checkpoint_bytes": ckpt_path.stat().st_size,
        "device": str(device),
        "train_seconds": train_secs,
        "epochs_ran": len(history),
        "best_epoch": best_ep,
        "best_val_loss": round(best_val_loss, 4),
        "best_val_acc": round(best_val_acc, 4),
        "best_ep_train_acc": best_row["train_acc"],
        "best_ep_acc_gap": best_row["acc_gap"],
        "best_ep_loss_gap": best_row["loss_gap"],
        "final_ep_acc_gap": history[-1]["acc_gap"],
        "final_ep_loss_gap": history[-1]["loss_gap"],
        "num_classes": len(eligible_keys),
        "splits": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows), "ood_val": len(ood_val_rows), "ood_test": len(ood_test_rows)},
        "test_top1": round(top1, 4),
        "test_top3": round(top3, 4),
        "test_macro_precision": round(float(p_mac), 4),
        "test_macro_recall": round(float(r_mac), 4),
        "test_macro_f1": round(float(f1_mac), 4),
        "test_weighted_f1": round(float(f1_wt), 4),
        "ood_val_calibration": {"msp": cal_msp, "cosine": cal_cos, "dual": cal_dual},
        "ood_test_blind_eval": {
            "msp": eval_msp,
            "cosine": eval_cos,
            "dual": eval_dual,
            "dual_pr_auc": round(dual_pr_auc, 4),
            "cos_pr_auc": round(cos_pr_auc, 4),
            "dual_at_v3_frozen_thr": eval_dual_v3thr,
            "close_relative_dual": cr_eval,
            "close_relative_pr_auc": round(cr_pr_auc, 4),
        },
        "underrepresented_classes_train_lt_5": underrep_flags,
        "history": history,
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[IMAGE V3.1 DONE] {train_secs}s | best_ep={best_ep}/{len(history)} (va_loss={best_val_loss:.4f}) | TEST Top-1={top1*100:.2f}% Top-3={top3*100:.2f}% Macro-F1={f1_mac*100:.2f}% | OOD dual AUROC={eval_dual['auroc']} PR-AUC={dual_pr_auc:.4f} | cos AUROC={eval_cos['auroc']} | cr AUROC={cr_eval.get('auroc','n/a')}", flush=True)
    return metrics


if __name__ == "__main__":
    train_v3_1()
