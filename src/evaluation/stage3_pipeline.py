"""Stage 3 end-to-end Quality-Gated Novelty Discovery & Ecological Evidence Pipeline.

Runs independently per modality:
- Visual: animals (384-dim DINOv2) & plants (384-dim DINOv2)
- Audio: BirdNET 3.0 (1,280-dim)

Never mixes audio and visual feature spaces. Fits references on TRAIN, calibrates
thresholds on VALIDATION, evaluates on HELD-OUT TEST, clusters unfamiliar/validation+test
candidates with HDBSCAN, correlates ecological metadata with strict provenance,
and generates visualizations + JSON/Markdown reports.
"""

from __future__ import annotations

import csv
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

from src.evaluation.ecological_correlator import EcologicalCorrelator
from src.evaluation.novelty_clustering import run_hdbscan_clustering
from src.evaluation.novelty_scorer import ReferenceNoveltyModel
from src.evaluation.quality_gates import assess_audio_quality, assess_visual_quality
from src.training.birdnet_baseline import _resolve_readable_audio_path
from src.utils.path_manager import PathManager, load_yaml_config


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _load_image_geo_lookup(root: Path) -> dict[str, dict[str, str]]:
    rows = _read_csv(root / "datasets/metadata/image_records.csv")
    return {r["image_id"]: r for r in rows if r.get("image_id")}


def _load_audio_geo_lookup(root: Path) -> dict[str, dict[str, str]]:
    lookup: dict[str, dict[str, str]] = {}
    for fn in ("phase3_audio_manifest.csv", "phase3b_audio_manifest.csv", "phase3c_audio_manifest.csv"):
        for r in _read_csv(root / "datasets/metadata" / fn):
            sha = (r.get("sha256") or "").strip().lower()
            if sha and sha not in lookup:
                lookup[sha] = r
    return lookup


def _plot_embedding_pca(
    embeddings: np.ndarray,
    triage_states: list[str],
    cluster_labels: list[int],
    title: str,
    out_path: Path,
) -> None:
    if len(embeddings) < 3:
        return
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(embeddings)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=130)
    state_colors = {
        "known": "#2ca02c",
        "uncertain_known": "#ff7f0e",
        "potentially_unfamiliar_biological": "#d62728",
        "poor_quality_or_noise": "#7f7f7f",
    }
    for state, color in state_colors.items():
        mask = np.array([s == state for s in triage_states], dtype=bool)
        if np.any(mask):
            axes[0].scatter(coords[mask, 0], coords[mask, 1], c=color, label=f"{state} ({int(np.sum(mask))})", s=18, alpha=0.75)
    axes[0].set_title(f"{title} — Triage States (PCA 2D)")
    axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    axes[0].legend(fontsize=8)

    cl_arr = np.asarray(cluster_labels)
    noise_m = cl_arr == -1
    if np.any(noise_m):
        axes[1].scatter(coords[noise_m, 0], coords[noise_m, 1], c="#bbbbbb", label=f"noise -1 ({int(np.sum(noise_m))})", s=14, alpha=0.6)
    for cid in sorted(c for c in set(cl_arr.tolist()) if c != -1):
        cm = cl_arr == cid
        axes[1].scatter(coords[cm, 0], coords[cm, 1], label=f"cluster {cid} ({int(np.sum(cm))})", s=20, alpha=0.8)
    axes[1].set_title(f"{title} — HDBSCAN Clusters (PCA 2D)")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].legend(fontsize=7, ncol=2)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_score_distributions(
    visual_rows: list[dict[str, Any]],
    audio_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=130)
    if visual_rows:
        cos_v = [r["max_cosine_sim"] for r in visual_rows]
        axes[0].hist(cos_v, bins=30, color="#1f77b4", alpha=0.8, edgecolor="white")
        axes[0].axvline(visual_rows[0]["thresholds"]["cosine_sim_min"], color="#d62728", linestyle="--", label="Val 5% threshold")
        axes[0].set_title("Visual (Animals+Plants) Prototype Cosine Similarity")
        axes[0].set_xlabel("Max Cosine Similarity")
        axes[0].set_ylabel("Count")
        axes[0].legend(fontsize=8)
    if audio_rows:
        cos_a = [r["max_cosine_sim"] for r in audio_rows]
        axes[1].hist(cos_a, bins=15, color="#9467bd", alpha=0.8, edgecolor="white")
        axes[1].axvline(audio_rows[0]["thresholds"]["cosine_sim_min"], color="#d62728", linestyle="--", label="Val 5% threshold")
        axes[1].set_title("Audio (BirdNET 3.0) Prototype Cosine Similarity")
        axes[1].set_xlabel("Max Cosine Similarity")
        axes[1].set_ylabel("Count")
        axes[1].legend(fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def run_stage3_pipeline(root_dir: str | Path | None = None) -> dict[str, Any]:
    """Execute full Stage 3 quality gating, novelty scoring, HDBSCAN, and ecological correlation."""
    pm = PathManager.from_root(root_dir)
    cfg = load_yaml_config(pm.configs_dir / "novelty_config.yaml")
    qg_vis = cfg["quality_gates"]["visual"]
    qg_aud = cfg["quality_gates"]["audio"]
    ns_cfg = cfg["novelty_scoring"]
    hd_cfg = cfg["hdbscan"]
    eco_cfg = cfg["ecological_correlation"]

    emb_dir = pm.processed_dir / "embeddings"
    img_geo = _load_image_geo_lookup(pm.root)
    aud_geo = _load_audio_geo_lookup(pm.root)
    correlator = EcologicalCorrelator(
        pm.root,
        max_nasa_distance_deg=float(eco_cfg["max_nasa_power_distance_deg"]),
        min_year=int(eco_cfg["min_supported_year"]),
        max_year=int(eco_cfg["max_supported_year"]),
    )

    all_results: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "config": cfg,
        "modalities": {},
    }
    visual_eval_rows_all: list[dict[str, Any]] = []
    audio_eval_rows_all: list[dict[str, Any]] = []
    sample_explanations: list[dict[str, Any]] = []
    eco_examples: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. Visual Modalities: animals & plants
    # ------------------------------------------------------------------
    for kingdom in ("animals", "plants"):
        tr_npz = np.load(emb_dir / f"dinov2_vits14_{kingdom}_train.npz")
        va_npz = np.load(emb_dir / f"dinov2_vits14_{kingdom}_validation.npz")
        te_npz = np.load(emb_dir / f"dinov2_vits14_{kingdom}_test.npz")

        with (pm.models_dir / f"dinov2_vits14_{kingdom}_classifier.pkl").open("rb") as fh:
            ckpt = pickle.load(fh)
        clf = ckpt["classifier"]
        cls_names = ckpt["class_names"]

        # Fit reference on TRAIN only
        ref = ReferenceNoveltyModel(f"visual_{kingdom}").fit(tr_npz["embeddings"], tr_npz["species_ids"])

        # Quality gate on validation & test
        def _assess_split(split_name: str, npz_data: Any) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
            manifest_rows = _read_csv(pm.split_csv(kingdom, split_name))
            qas = []
            for i, row in enumerate(manifest_rows):
                qa = assess_visual_quality(
                    pm.root / row["relative_image_path"],
                    embedding=npz_data["embeddings"][i],
                    min_side_px=int(qg_vis["min_side_px"]),
                    min_blur_variance=float(qg_vis["min_blur_variance"]),
                    min_embedding_norm=float(qg_vis["min_embedding_norm"]),
                ).to_dict()
                qas.append(qa)
            return qas, manifest_rows

        va_qas, va_manifest = _assess_split("validation", va_npz)
        te_qas, te_manifest = _assess_split("test", te_npz)

        # Calibrate thresholds on VALIDATION only
        thresholds = ref.calibrate_thresholds(
            va_npz["embeddings"],
            clf,
            cls_names,
            val_quality_passed=[q["passed"] for q in va_qas],
            cosine_quantile=float(ns_cfg["validation_cosine_quantile"]),
            mahalanobis_quantile=float(ns_cfg["validation_mahalanobis_quantile"]),
            entropy_quantile=float(ns_cfg["validation_entropy_quantile"]),
            prob_margin_min=float(ns_cfg["min_prob_margin"]),
        )

        va_triage = ref.triage(va_npz["embeddings"], clf, cls_names, va_qas)
        te_triage = ref.triage(te_npz["embeddings"], clf, cls_names, te_qas)

        # HDBSCAN on held-out TEST embeddings (and separately on unfamiliar/uncertain subset)
        te_obs_ids = [r["image_id"] for r in te_manifest]
        hdb_all = run_hdbscan_clustering(
            te_npz["embeddings"],
            te_obs_ids,
            modality=f"visual_{kingdom}_test",
            min_cluster_size=int(hd_cfg["visual"]["min_cluster_size"]),
            min_samples=int(hd_cfg["visual"]["min_samples"]),
            metric=str(hd_cfg["visual"]["metric"]),
            metadata_rows=te_triage,
        )

        unfam_idx = [i for i, r in enumerate(te_triage) if r["triage_state"] in ("potentially_unfamiliar_biological", "uncertain_known")]
        hdb_unfam = run_hdbscan_clustering(
            te_npz["embeddings"][unfam_idx] if unfam_idx else np.zeros((0, 384), dtype=np.float32),
            [te_obs_ids[i] for i in unfam_idx],
            modality=f"visual_{kingdom}_flagged_test",
            min_cluster_size=min(3, max(2, len(unfam_idx))),
            min_samples=2,
            metric=str(hd_cfg["visual"]["metric"]),
            metadata_rows=[te_triage[i] for i in unfam_idx],
        )

        # Correlate ecological context & persist CSV
        out_rows = []
        eco_linked_counts = Counter()
        for i, (m_row, t_res, qa) in enumerate(zip(te_manifest, te_triage, va_qas if False else te_qas)):
            img_id = m_row["image_id"]
            g_meta = img_geo.get(img_id, {})
            eco = correlator.correlate(
                species_id=t_res["predicted_known_class"],
                latitude=g_meta.get("latitude"),
                longitude=g_meta.get("longitude"),
                observation_date=g_meta.get("observation_date"),
                observation_id=m_row.get("original_image_id") or img_id,
                modality=f"visual_{kingdom}",
            )
            if eco["geo_linked"]:
                eco_linked_counts["geo_linked"] += 1
            if eco["raster_linked"]:
                eco_linked_counts["raster_linked"] += 1
            if eco["climate_linked"]:
                eco_linked_counts["climate_linked"] += 1
            if eco["globi_linked"]:
                eco_linked_counts["globi_linked"] += 1

            rec = {
                "observation_id": img_id,
                "original_observation_id": m_row.get("original_image_id", ""),
                "true_species_id": m_row["species_id"],
                "split": "test",
                "cluster_id": hdb_all["labels"][i],
                **{k: v for k, v in t_res.items() if k != "thresholds"},
                "quality_reasons": ";".join(qa["reasons"]),
                "geo_linked": eco["geo_linked"],
                "raster_linked": eco["raster_linked"],
                "climate_linked": eco["climate_linked"],
                "globi_linked": eco["globi_linked"],
            }
            out_rows.append(rec)
            visual_eval_rows_all.append({**rec, "thresholds": t_res["thresholds"]})

            if len(sample_explanations) < 6 and t_res["triage_state"] != "known":
                sample_explanations.append({"observation": rec, "quality_metrics": qa["metrics"], "ecological_context": eco})
            if len(eco_examples) < 4 and eco["raster_linked"] and eco["climate_linked"]:
                eco_examples.append({"observation_id": img_id, "species_id": t_res["predicted_known_class"], "ecological_evidence": eco})

        csv_path = pm.reports_dir / f"stage3_{kingdom}_novelty_results.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
            w.writeheader()
            w.writerows(out_rows)

        _plot_embedding_pca(
            te_npz["embeddings"],
            [r["triage_state"] for r in te_triage],
            hdb_all["labels"],
            title=f"DINOv2 {kingdom.title()} Test",
            out_path=pm.reports_dir / f"stage3_{kingdom}_embeddings_pca.png",
        )

        te_states = Counter(r["triage_state"] for r in te_triage)
        va_states = Counter(r["triage_state"] for r in va_triage)
        all_results["modalities"][f"visual_{kingdom}"] = {
            "embedding_dim": int(te_npz["embeddings"].shape[1]),
            "thresholds": thresholds.to_dict(),
            "validation_triage_counts": dict(va_states),
            "test_triage_counts": dict(te_states),
            "test_false_unfamiliar_rate": round(te_states.get("potentially_unfamiliar_biological", 0) / max(len(te_triage), 1), 4),
            "test_quality_rejected_count": te_states.get("poor_quality_or_noise", 0),
            "hdbscan_test_all": {k: v for k, v in hdb_all.items() if k != "labels"},
            "hdbscan_test_flagged": {k: v for k, v in hdb_unfam.items() if k != "labels"},
            "ecological_linkage_counts": dict(eco_linked_counts),
        }

    # ------------------------------------------------------------------
    # 2. Audio Modality: BirdNET 3.0 (1,280-dim)
    # ------------------------------------------------------------------
    aud_tr = np.load(emb_dir / "birdnet_v3_audio_train.npz")
    aud_va = np.load(emb_dir / "birdnet_v3_audio_validation.npz")
    aud_te = np.load(emb_dir / "birdnet_v3_audio_test.npz")

    with (pm.models_dir / "birdnet_v3_audio_classifier.pkl").open("rb") as fh:
        aud_ckpt = pickle.load(fh)
    aud_clf = aud_ckpt["classifier"]
    aud_cls = aud_ckpt["evaluated_species"]

    # Fit reference ONLY on evaluated sufficient-sample species in TRAIN
    tr_eval_mask = np.array([s in aud_cls for s in aud_tr["species_ids"]], dtype=bool)
    aud_ref = ReferenceNoveltyModel("audio_birdnet_v3").fit(
        aud_tr["embeddings"][tr_eval_mask],
        aud_tr["species_ids"][tr_eval_mask],
    )

    def _assess_audio_split(split_name: str, npz_data: Any) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        manifest = _read_csv(pm.splits_dir / f"audio_{split_name}.csv")
        qas = []
        for i, row in enumerate(manifest):
            p, _ = _resolve_readable_audio_path(pm.root, row)
            qa = assess_audio_quality(
                p,
                embedding=npz_data["embeddings"][i],
                valid_encoded=bool(npz_data["valid_mask"][i]),
                min_duration_s=float(qg_aud["min_duration_s"]),
                min_rms=float(qg_aud["min_rms"]),
                max_clipping_ratio=float(qg_aud["max_clipping_ratio"]),
                min_snr_db=float(qg_aud["min_snr_db"]),
                min_embedding_norm=float(qg_aud["min_embedding_norm"]),
            ).to_dict()
            qas.append(qa)
        return qas, manifest

    aud_va_qas, aud_va_manifest = _assess_audio_split("validation", aud_va)
    aud_te_qas, aud_te_manifest = _assess_audio_split("test", aud_te)

    # Calibrate on validation observations belonging to evaluated species
    va_eval_mask = np.array([s in aud_cls for s in aud_va["species_ids"]], dtype=bool)
    aud_thresholds = aud_ref.calibrate_thresholds(
        aud_va["embeddings"][va_eval_mask],
        aud_clf,
        aud_cls,
        val_quality_passed=[aud_va_qas[i]["passed"] for i, ok in enumerate(va_eval_mask) if ok],
        cosine_quantile=float(ns_cfg["validation_cosine_quantile"]),
        mahalanobis_quantile=float(ns_cfg["validation_mahalanobis_quantile"]),
        entropy_quantile=float(ns_cfg["validation_entropy_quantile"]),
        prob_margin_min=float(ns_cfg["min_prob_margin"]),
    )

    aud_va_triage = aud_ref.triage(aud_va["embeddings"], aud_clf, aud_cls, aud_va_qas)
    aud_te_triage = aud_ref.triage(aud_te["embeddings"], aud_clf, aud_cls, aud_te_qas)

    aud_te_ids = [r["audio_id"] for r in aud_te_manifest]
    aud_hdb = run_hdbscan_clustering(
        aud_te["embeddings"],
        aud_te_ids,
        modality="audio_birdnet_v3_test",
        min_cluster_size=int(hd_cfg["audio"]["min_cluster_size"]),
        min_samples=int(hd_cfg["audio"]["min_samples"]),
        metric=str(hd_cfg["audio"]["metric"]),
        metadata_rows=aud_te_triage,
    )

    aud_out_rows = []
    aud_eco_counts = Counter()
    for i, (m_row, t_res, qa) in enumerate(zip(aud_te_manifest, aud_te_triage, aud_te_qas)):
        sha = (m_row.get("sha256") or "").strip().lower()
        g_meta = aud_geo.get(sha, {})
        eco = correlator.correlate(
            species_id=t_res["predicted_known_class"],
            latitude=g_meta.get("latitude"),
            longitude=g_meta.get("longitude"),
            observation_date=g_meta.get("recording_date"),
            observation_id=m_row.get("external_inat_obs_id") or m_row.get("recording_or_obs_id") or m_row["audio_id"],
            modality="audio",
        )
        if eco["geo_linked"]:
            aud_eco_counts["geo_linked"] += 1
        if eco["raster_linked"]:
            aud_eco_counts["raster_linked"] += 1
        if eco["climate_linked"]:
            aud_eco_counts["climate_linked"] += 1
        if eco["globi_linked"]:
            aud_eco_counts["globi_linked"] += 1

        rec = {
            "observation_id": m_row["audio_id"],
            "recording_or_obs_id": m_row.get("recording_or_obs_id", ""),
            "external_inat_obs_id": m_row.get("external_inat_obs_id", ""),
            "true_species_id": m_row["species_id"],
            "split": "test",
            "cluster_id": aud_hdb["labels"][i],
            **{k: v for k, v in t_res.items() if k != "thresholds"},
            "quality_reasons": ";".join(qa["reasons"]),
            "geo_linked": eco["geo_linked"],
            "raster_linked": eco["raster_linked"],
            "climate_linked": eco["climate_linked"],
            "globi_linked": eco["globi_linked"],
        }
        aud_out_rows.append(rec)
        audio_eval_rows_all.append({**rec, "thresholds": t_res["thresholds"]})
        if len(sample_explanations) < 8 and t_res["triage_state"] != "known":
            sample_explanations.append({"observation": rec, "quality_metrics": qa["metrics"], "ecological_context": eco})

    aud_csv = pm.reports_dir / "stage3_audio_novelty_results.csv"
    with aud_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(aud_out_rows[0].keys()))
        w.writeheader()
        w.writerows(aud_out_rows)

    _plot_embedding_pca(
        aud_te["embeddings"],
        [r["triage_state"] for r in aud_te_triage],
        aud_hdb["labels"],
        title="BirdNET 3.0 Audio Test",
        out_path=pm.reports_dir / "stage3_audio_embeddings_pca.png",
    )
    _plot_score_distributions(
        visual_eval_rows_all,
        audio_eval_rows_all,
        out_path=pm.reports_dir / "stage3_novelty_score_distributions.png",
    )

    aud_te_states = Counter(r["triage_state"] for r in aud_te_triage)
    aud_va_states = Counter(r["triage_state"] for r in aud_va_triage)
    all_results["modalities"]["audio_birdnet_v3"] = {
        "embedding_dim": int(aud_te["embeddings"].shape[1]),
        "evaluated_known_classes": aud_cls,
        "thresholds": aud_thresholds.to_dict(),
        "validation_triage_counts": dict(aud_va_states),
        "test_triage_counts": dict(aud_te_states),
        "test_false_unfamiliar_rate": round(aud_te_states.get("potentially_unfamiliar_biological", 0) / max(len(aud_te_triage), 1), 4),
        "test_quality_rejected_count": aud_te_states.get("poor_quality_or_noise", 0),
        "hdbscan_test_all": {k: v for k, v in aud_hdb.items() if k != "labels"},
        "ecological_linkage_counts": dict(aud_eco_counts),
    }

    all_results["sample_candidate_explanations"] = sample_explanations
    all_results["ecological_linkage_examples"] = eco_examples
    all_results["limitations"] = [
        "No labelled unknown-species ground-truth set exists in the repository; false-unfamiliar rate is measured on known held-out test observations.",
        "Visual and audio modalities are evaluated and clustered independently because only 1 paired observation (iNat 148511144) exists.",
        "ESA WorldCover 10m and Copernicus DEM 90m rasters cover Western Ghats AOIs only; observations outside those bounds retain geo_linked=True without fabricated raster values.",
    ]

    (pm.reports_dir / "stage3_novelty_report.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    # Write concise Markdown report
    md_lines = [
        "# Stage 3 — Quality-Gated Novelty Discovery & Ecological Correlation Report",
        "",
        f"- **Generated (UTC):** `{all_results['generated_at_utc']}`",
        "- **Constraint:** No labelled unknown-species ground truth exists; flagged candidates are for expert review, never automated species-discovery claims.",
        "",
        "## Modality Summary (Held-Out Test)",
        "",
        "| Modality | Dim | Known | Uncertain Known | Poor Quality | Potentially Unfamiliar | False Unfamiliar Rate | HDBSCAN Clusters (Noise) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for m_name, m_data in all_results["modalities"].items():
        tc = m_data["test_triage_counts"]
        hb = m_data["hdbscan_test_all"]
        md_lines.append(
            f"| {m_name} | {m_data['embedding_dim']} | {tc.get('known', 0)} | {tc.get('uncertain_known', 0)} | "
            f"{tc.get('poor_quality_or_noise', 0)} | {tc.get('potentially_unfamiliar_biological', 0)} | "
            f"{m_data['test_false_unfamiliar_rate']:.4f} | {hb['num_clusters']} ({hb['noise_count']} noise) |"
        )
    (pm.reports_dir / "stage3_novelty_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return all_results
