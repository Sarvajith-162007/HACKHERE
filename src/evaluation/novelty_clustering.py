"""Independent modality HDBSCAN clustering for recurring unfamiliar pattern discovery.

Never merges visual (384-dim) and audio (1280-dim) embeddings into a shared cluster space.
Uses L2-normalized original embeddings directly (never UMAP coordinates).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Sequence

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import normalize


def run_hdbscan_clustering(
    embeddings: np.ndarray,
    observation_ids: Sequence[str],
    modality: str,
    min_cluster_size: int = 5,
    min_samples: int = 3,
    metric: str = "euclidean",
    metadata_rows: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run HDBSCAN on a single modality's L2-normalized embeddings."""
    n = len(embeddings)
    if n == 0:
        return {
            "modality": modality,
            "num_observations": 0,
            "num_clusters": 0,
            "noise_count": 0,
            "silhouette_score": None,
            "davies_bouldin_index": None,
            "labels": [],
            "clusters": [],
        }

    embs = normalize(np.asarray(embeddings, dtype=np.float32), norm="l2", axis=1)
    eff_min_cluster = min(min_cluster_size, max(2, n))
    eff_min_samples = min(min_samples, eff_min_cluster)

    if n < 2:
        labels = np.array([-1] * n, dtype=int)
    else:
        clusterer = HDBSCAN(
            min_cluster_size=eff_min_cluster,
            min_samples=eff_min_samples,
            metric=metric,
        )
        labels = clusterer.fit_predict(embs)

    unique_clusters = sorted(c for c in set(labels.tolist()) if c != -1)
    noise_count = int(np.sum(labels == -1))

    non_noise_mask = labels != -1
    sil_score: float | None = None
    db_index: float | None = None
    if len(unique_clusters) >= 2 and int(np.sum(non_noise_mask)) > len(unique_clusters):
        sil_score = round(float(silhouette_score(embs[non_noise_mask], labels[non_noise_mask])), 4)
        db_index = round(float(davies_bouldin_score(embs[non_noise_mask], labels[non_noise_mask])), 4)

    # Summarize each cluster and identify representative observations closest to centroid
    by_cluster: dict[int, list[int]] = defaultdict(list)
    for idx, cid in enumerate(labels.tolist()):
        if cid != -1:
            by_cluster[cid].append(idx)

    cluster_summaries: list[dict[str, Any]] = []
    for cid in unique_clusters:
        idxs = by_cluster[cid]
        c_embs = embs[idxs]
        centroid = normalize(np.mean(c_embs, axis=0, keepdims=True), norm="l2", axis=1)[0]
        sims = c_embs @ centroid
        rep_order = np.argsort(-sims)[:3]
        rep_obs = [str(observation_ids[idxs[k]]) for k in rep_order]

        species_hist: dict[str, int] = {}
        triage_hist: dict[str, int] = {}
        if metadata_rows is not None:
            sp_c = Counter(str(metadata_rows[i].get("predicted_known_class", "unknown")) for i in idxs)
            tr_c = Counter(str(metadata_rows[i].get("triage_state", "unknown")) for i in idxs)
            species_hist = dict(sp_c.most_common(5))
            triage_hist = dict(tr_c.most_common(5))

        cluster_summaries.append(
            {
                "cluster_id": int(cid),
                "modality": modality,
                "size": len(idxs),
                "representative_observation_ids": rep_obs,
                "mean_centroid_cosine": round(float(np.mean(sims)), 4),
                "predicted_class_distribution": species_hist,
                "triage_state_distribution": triage_hist,
            }
        )

    cluster_summaries.sort(key=lambda c: c["size"], reverse=True)
    return {
        "modality": modality,
        "num_observations": n,
        "min_cluster_size": eff_min_cluster,
        "min_samples": eff_min_samples,
        "metric": metric,
        "num_clusters": len(unique_clusters),
        "noise_count": noise_count,
        "noise_fraction": round(noise_count / max(n, 1), 4),
        "silhouette_score": sil_score,
        "davies_bouldin_index": db_index,
        "labels": [int(x) for x in labels.tolist()],
        "clusters": cluster_summaries,
    }
