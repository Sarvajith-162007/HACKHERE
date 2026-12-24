"""Controlled BirdNET 3.0 vs Perch v2 representation & novelty comparison.

Phases D & E of Stage 5:
- Never merges BirdNET (1,280-dim) and Perch v2 (1,536-dim) feature spaces.
- Compares intra-class vs inter-class cosine similarity, Silhouette & Davies-Bouldin
  indices, classification accuracy/F1, and novelty-triage compatibility on the exact
  same Stage 1 audio split manifests.
"""

from __future__ import annotations

import json
import pickle
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import normalize

from src.evaluation.novelty_clustering import run_hdbscan_clustering
from src.evaluation.novelty_scorer import ReferenceNoveltyModel
from src.utils.path_manager import PathManager


def compute_representation_separability(embeddings: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Compute intra-class cosine similarity, inter-class centroid similarity, and cluster indices."""
    embs = normalize(np.asarray(embeddings, dtype=np.float32), norm="l2", axis=1)
    classes = sorted(set(labels.tolist()))

    intra_sims: list[float] = []
    centroids: list[np.ndarray] = []
    for cls in classes:
        cls_e = embs[labels == cls]
        centroid = normalize(np.mean(cls_e, axis=0, keepdims=True), norm="l2", axis=1)[0]
        centroids.append(centroid)
        if len(cls_e) >= 2:
            sim_mat = cls_e @ cls_e.T
            triu = sim_mat[np.triu_indices(len(cls_e), k=1)]
            intra_sims.append(float(np.mean(triu)))

    cent_mat = np.vstack(centroids)
    if len(cent_mat) >= 2:
        c_sim = cent_mat @ cent_mat.T
        inter_vals = c_sim[np.triu_indices(len(cent_mat), k=1)]
        inter_mean = float(np.mean(inter_vals))
    else:
        inter_mean = 0.0

    intra_mean = float(np.mean(intra_sims)) if intra_sims else 0.0
    sil = float(silhouette_score(embs, labels)) if len(classes) >= 2 and len(embs) > len(classes) else None
    db = float(davies_bouldin_score(embs, labels)) if len(classes) >= 2 and len(embs) > len(classes) else None

    return {
        "num_samples": int(len(embs)),
        "num_classes": len(classes),
        "mean_intra_class_cosine": round(intra_mean, 4),
        "mean_inter_centroid_cosine": round(inter_mean, 4),
        "separability_margin": round(intra_mean - inter_mean, 4),
        "silhouette_score": round(sil, 4) if sil is not None else None,
        "davies_bouldin_index": round(db, 4) if db is not None else None,
    }


def _evaluate_novelty_compatibility(
    emb_prefix: str,
    ckpt_name: str,
    pm: PathManager,
) -> dict[str, Any]:
    emb_dir = pm.processed_dir / "embeddings"
    tr = np.load(emb_dir / f"{emb_prefix}_train.npz")
    va = np.load(emb_dir / f"{emb_prefix}_validation.npz")
    te = np.load(emb_dir / f"{emb_prefix}_test.npz")

    with (pm.models_dir / ckpt_name).open("rb") as fh:
        ckpt = pickle.load(fh)
    clf = ckpt["classifier"]
    eval_cls = ckpt["evaluated_species"]

    tr_mask = np.array([s in eval_cls for s in tr["species_ids"]], dtype=bool)
    va_mask = np.array([s in eval_cls for s in va["species_ids"]], dtype=bool)

    ref = ReferenceNoveltyModel(emb_prefix).fit(tr["embeddings"][tr_mask], tr["species_ids"][tr_mask])
    thresholds = ref.calibrate_thresholds(va["embeddings"][va_mask], clf, eval_cls)

    te_qas = [{"passed": bool(m), "status": "acceptable" if m else "poor_quality_or_noise", "reasons": []} for m in te["valid_mask"]]
    triage = ref.triage(te["embeddings"], clf, eval_cls, te_qas)
    triage_counts = Counter(r["triage_state"] for r in triage)

    hdb = run_hdbscan_clustering(
        te["embeddings"],
        [str(x) for x in te["audio_ids"]],
        modality=f"{emb_prefix}_test",
        min_cluster_size=3,
        min_samples=2,
        metadata_rows=triage,
    )

    sep_train_eval = compute_representation_separability(tr["embeddings"][tr_mask], tr["species_ids"][tr_mask])
    sep_test = compute_representation_separability(te["embeddings"], te["species_ids"])

    return {
        "thresholds": thresholds.to_dict(),
        "test_triage_counts": dict(triage_counts),
        "test_false_unfamiliar_rate": round(triage_counts.get("potentially_unfamiliar_biological", 0) / max(len(triage), 1), 4),
        "test_mean_cosine_sim": round(float(np.mean([r["max_cosine_sim"] for r in triage])), 4),
        "separability_train_4spp": sep_train_eval,
        "separability_test_4spp": sep_test,
        "hdbscan_test": {k: v for k, v in hdb.items() if k != "labels"},
    }


def _plot_pca_comparison(pm: PathManager) -> None:
    emb_dir = pm.processed_dir / "embeddings"
    bn_tr = np.load(emb_dir / "birdnet_v3_audio_train.npz")
    pv_tr = np.load(emb_dir / "perch_v2_audio_train.npz")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=130)
    for ax, npz, title in (
        (axes[0], bn_tr, "BirdNET 3.0 Train (1,280-dim)"),
        (axes[1], pv_tr, "Perch v2 Train (1,536-dim)"),
    ):
        embs = normalize(npz["embeddings"], norm="l2", axis=1)
        labels = npz["species_ids"]
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(embs)
        for sp in sorted(set(labels.tolist())):
            m = labels == sp
            ax.scatter(coords[m, 0], coords[m, 1], label=f"{sp} ({int(np.sum(m))})", s=28, alpha=0.8)
        ax.set_title(title)
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
        ax.legend(fontsize=7, loc="best")

    fig.tight_layout()
    out_p = pm.reports_dir / "stage5_birdnet_vs_perch_pca.png"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p)
    plt.close(fig)


def run_audio_model_comparison(root_dir: str | Path | None = None) -> dict[str, Any]:
    """Compare BirdNET 3.0 and Perch v2 classification, separability, and novelty fit."""
    pm = PathManager.from_root(root_dir)
    bn_rep = json.loads((pm.reports_dir / "birdnet_audio_eval_report.json").read_text(encoding="utf-8"))
    pv_rep = json.loads((pm.reports_dir / "perch_v2_audio_eval_report.json").read_text(encoding="utf-8"))

    bn_nov = _evaluate_novelty_compatibility("birdnet_v3_audio", "birdnet_v3_audio_classifier.pkl", pm)
    pv_nov = _evaluate_novelty_compatibility("perch_v2_audio", "perch_v2_audio_classifier.pkl", pm)
    _plot_pca_comparison(pm)

    comparison = {
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "evaluated_species_4way": bn_rep["evaluated_species"],
        "excluded_low_sample_species": bn_rep["excluded_low_sample_species"],
        "models": {
            "birdnet_v3": {
                "embedding_dim": bn_rep["embedding_dim"],
                "validation_accuracy": bn_rep["validation_metrics"]["accuracy"],
                "test_accuracy": bn_rep["test_metrics"]["accuracy"],
                "test_macro_f1": bn_rep["test_metrics"]["macro_f1"],
                "test_weighted_f1": bn_rep["test_metrics"]["weighted_f1"],
                "test_top3_accuracy": bn_rep["test_metrics"].get("top3_accuracy"),
                "per_class_test": bn_rep["test_metrics"]["per_class"],
                "extraction_stats": bn_rep["extraction_stats"],
                "novelty_and_separability": bn_nov,
            },
            "perch_v2": {
                "embedding_dim": pv_rep["embedding_dim"],
                "validation_accuracy": pv_rep["validation_metrics"]["accuracy"],
                "test_accuracy": pv_rep["test_metrics"]["accuracy"],
                "test_macro_f1": pv_rep["test_metrics"]["macro_f1"],
                "test_weighted_f1": pv_rep["test_metrics"]["weighted_f1"],
                "test_top3_accuracy": pv_rep["test_metrics"].get("top3_accuracy"),
                "per_class_test": pv_rep["test_metrics"]["per_class"],
                "extraction_stats": pv_rep["extraction_stats"],
                "novelty_and_separability": pv_nov,
            },
        },
        "notes": [
            "Feature spaces are kept strictly separate (1280-dim BirdNET vs 1536-dim Perch v2).",
            "5 low-sample species (1-3 recordings) are excluded from 3-way test evaluation.",
        ],
    }

    (pm.reports_dir / "stage5_audio_model_comparison.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )

    md = [
        "# Stage 5 — BirdNET 3.0 vs. Perch v2 Comparative Audio Evaluation",
        "",
        f"- **Generated (UTC):** `{comparison['generated_at_utc']}`",
        f"- **Evaluated Species (3-way splits):** `{', '.join(comparison['evaluated_species_4way'])}`",
        f"- **Excluded Low-Sample Species (1–3 clips):** `{', '.join(comparison['excluded_low_sample_species'])}`",
        "",
        "## Overall Test Metrics & Separability",
        "",
        "| Model | Dim | Test Acc | Macro F1 | Weighted F1 | Top-3 Acc | Train Sep Margin | Test Silhouette | False Unfamiliar |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m_key, m_label in (("birdnet_v3", "BirdNET 3.0"), ("perch_v2", "Perch v2")):
        d = comparison["models"][m_key]
        nov = d["novelty_and_separability"]
        md.append(
            f"| {m_label} | {d['embedding_dim']} | {d['test_accuracy']:.4f} | {d['test_macro_f1']:.4f} | "
            f"{d['test_weighted_f1']:.4f} | {d['test_top3_accuracy']:.4f} | "
            f"{nov['separability_train_4spp']['separability_margin']:.4f} | "
            f"{nov['separability_test_4spp']['silhouette_score']} | {nov['test_false_unfamiliar_rate']:.4f} |"
        )
    (pm.reports_dir / "stage5_audio_model_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return comparison
