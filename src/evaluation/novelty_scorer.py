"""Quality-gated novelty scoring for visual (384-dim) and audio (1280-dim) embeddings.

Distinguishes four mutually exclusive triage states:
1. ``poor_quality_or_noise``: failed modality quality gate (excluded before novelty scoring).
2. ``potentially_unfamiliar_biological``: acceptable quality, yet distant from all known
   training prototypes in BOTH cosine similarity and Mahalanobis distance.
3. ``uncertain_known``: acceptable quality, not unfamiliar, but ambiguous classifier
   confidence (high entropy / low margin) or single-metric boundary disagreement.
4. ``known``: acceptable quality with consistent prototype, Mahalanobis, and classifier support.

Fits reference prototypes and Ledoit-Wolf covariance on TRAIN data only, and
calibrates thresholds on VALIDATION data only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import normalize


@dataclass
class NoveltyThresholds:
    """Calibrated thresholds for 4-state novelty triage."""

    cosine_sim_min: float
    mahalanobis_dist_max: float
    entropy_max: float
    prob_margin_min: float = 0.15

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def compute_predictive_entropy(probs: np.ndarray) -> np.ndarray:
    """Compute normalized Shannon entropy in [0, 1] per row."""
    p = np.clip(probs, 1e-12, 1.0)
    raw = -np.sum(p * np.log(p), axis=1)
    max_ent = np.log(max(probs.shape[1], 2))
    return (raw / max_ent).astype(np.float32)


class ReferenceNoveltyModel:
    """Prototype-cosine + Ledoit-Wolf Mahalanobis + classifier-entropy novelty scorer."""

    def __init__(self, modality: str) -> None:
        self.modality = modality
        self.class_names: list[str] = []
        self.prototypes: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.precision_matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.thresholds: NoveltyThresholds | None = None

    def fit(self, train_embeddings: np.ndarray, train_labels: Sequence[str]) -> "ReferenceNoveltyModel":
        """Fit class prototypes and shared Ledoit-Wolf precision matrix on TRAIN only."""
        embs = normalize(np.asarray(train_embeddings, dtype=np.float32), norm="l2", axis=1)
        labels = np.asarray(list(train_labels))
        self.class_names = sorted(set(labels.tolist()))

        protos = []
        residuals = []
        for cls in self.class_names:
            cls_embs = embs[labels == cls]
            mean_vec = np.mean(cls_embs, axis=0, keepdims=True)
            proto = normalize(mean_vec, norm="l2", axis=1)[0]
            protos.append(proto)
            residuals.append(cls_embs - proto[None, :])

        self.prototypes = np.vstack(protos).astype(np.float32)
        res_mat = np.vstack(residuals).astype(np.float64)
        lw = LedoitWolf(assume_centered=True).fit(res_mat)
        self.precision_matrix = lw.precision_.astype(np.float32)
        return self

    def score_raw(
        self,
        embeddings: np.ndarray,
        classifier: Any,
        classifier_classes: Sequence[str],
    ) -> dict[str, np.ndarray]:
        """Compute cosine similarity, Mahalanobis distance, entropy, margin, and top class."""
        embs = normalize(np.asarray(embeddings, dtype=np.float32), norm="l2", axis=1)

        # 1. Prototype cosine similarity (embeddings & prototypes are L2-normalized)
        cos_mat = embs @ self.prototypes.T
        best_proto_idx = np.argmax(cos_mat, axis=1)
        max_cos_sim = cos_mat[np.arange(len(embs)), best_proto_idx]
        nearest_proto_class = np.array([self.class_names[i] for i in best_proto_idx])

        # 2. Minimum Mahalanobis distance across known prototypes
        mahal_dists = np.empty((len(embs), len(self.class_names)), dtype=np.float32)
        for j, proto in enumerate(self.prototypes):
            diff = embs - proto[None, :]
            quad = np.sum((diff @ self.precision_matrix) * diff, axis=1)
            mahal_dists[:, j] = np.sqrt(np.maximum(quad, 0.0))
        min_mahal = np.min(mahal_dists, axis=1)

        # 3. Classifier probabilities, entropy, and top1-top2 margin
        probs = classifier.predict_proba(embs)
        sorted_p = np.sort(probs, axis=1)
        top1_prob = sorted_p[:, -1]
        top2_prob = sorted_p[:, -2] if probs.shape[1] >= 2 else np.zeros_like(top1_prob)
        margin = (top1_prob - top2_prob).astype(np.float32)
        entropy = compute_predictive_entropy(probs)
        pred_idx = np.argmax(probs, axis=1)
        pred_class = np.array([classifier_classes[i] for i in pred_idx])

        return {
            "max_cosine_sim": max_cos_sim.astype(np.float32),
            "nearest_prototype_class": nearest_proto_class,
            "min_mahalanobis_dist": min_mahal.astype(np.float32),
            "predictive_entropy": entropy,
            "top1_prob": top1_prob.astype(np.float32),
            "prob_margin": margin,
            "predicted_class": pred_class,
        }

    def calibrate_thresholds(
        self,
        val_embeddings: np.ndarray,
        classifier: Any,
        classifier_classes: Sequence[str],
        val_quality_passed: Sequence[bool] | None = None,
        cosine_quantile: float = 0.05,
        mahalanobis_quantile: float = 0.95,
        entropy_quantile: float = 0.95,
        prob_margin_min: float = 0.15,
    ) -> NoveltyThresholds:
        """Calibrate thresholds on acceptable-quality VALIDATION observations."""
        raw = self.score_raw(val_embeddings, classifier, classifier_classes)
        mask = np.asarray(val_quality_passed, dtype=bool) if val_quality_passed is not None else np.ones(len(val_embeddings), dtype=bool)
        if not np.any(mask):
            mask = np.ones(len(val_embeddings), dtype=bool)

        cos_thr = float(np.quantile(raw["max_cosine_sim"][mask], cosine_quantile))
        mah_thr = float(np.quantile(raw["min_mahalanobis_dist"][mask], mahalanobis_quantile))
        ent_thr = float(np.quantile(raw["predictive_entropy"][mask], entropy_quantile))

        self.thresholds = NoveltyThresholds(
            cosine_sim_min=round(cos_thr, 4),
            mahalanobis_dist_max=round(mah_thr, 4),
            entropy_max=round(ent_thr, 4),
            prob_margin_min=float(prob_margin_min),
        )
        return self.thresholds

    def triage(
        self,
        embeddings: np.ndarray,
        classifier: Any,
        classifier_classes: Sequence[str],
        quality_assessments: Sequence[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Assign 4-state triage labels and human-readable explanations."""
        if self.thresholds is None:
            raise RuntimeError("Call calibrate_thresholds() before triage().")

        raw = self.score_raw(embeddings, classifier, classifier_classes)
        thr = self.thresholds
        results: list[dict[str, Any]] = []

        for i in range(len(embeddings)):
            qa = quality_assessments[i]
            cos_sim = float(raw["max_cosine_sim"][i])
            mahal = float(raw["min_mahalanobis_dist"][i])
            ent = float(raw["predictive_entropy"][i])
            margin = float(raw["prob_margin"][i])
            top1_p = float(raw["top1_prob"][i])
            pred_cls = str(raw["predicted_class"][i])
            proto_cls = str(raw["nearest_prototype_class"][i])

            if not qa.get("passed", False):
                state = "poor_quality_or_noise"
                reasons = qa.get("reasons") or ["failed_quality_gate"]
                explanation = (
                    f"Separated before novelty scoring due to quality gate failure ({', '.join(reasons)}). "
                    "Not treated as an unfamiliar species candidate."
                )
            else:
                low_cos = cos_sim < thr.cosine_sim_min
                high_mahal = mahal > thr.mahalanobis_dist_max
                high_ent = ent > thr.entropy_max
                low_margin = margin < thr.prob_margin_min

                if low_cos and high_mahal:
                    state = "potentially_unfamiliar_biological"
                    explanation = (
                        f"Acceptable quality, but distant from all known training references "
                        f"(cosine_sim={cos_sim:.3f} < {thr.cosine_sim_min:.3f}; "
                        f"mahalanobis={mahal:.2f} > {thr.mahalanobis_dist_max:.2f}). "
                        f"Nearest known prototype: {proto_cls}. Flagged for expert review."
                    )
                elif high_ent or low_margin or low_cos or high_mahal:
                    state = "uncertain_known"
                    flags = []
                    if high_ent:
                        flags.append(f"entropy={ent:.3f}>{thr.entropy_max:.3f}")
                    if low_margin:
                        flags.append(f"margin={margin:.3f}<{thr.prob_margin_min:.3f}")
                    if low_cos:
                        flags.append(f"cosine_sim={cos_sim:.3f}<{thr.cosine_sim_min:.3f}")
                    if high_mahal:
                        flags.append(f"mahalanobis={mahal:.2f}>{thr.mahalanobis_dist_max:.2f}")
                    explanation = (
                        f"Acceptable biological observation near known species {pred_cls} "
                        f"(top1_prob={top1_p:.3f}), but ambiguous ({'; '.join(flags)})."
                    )
                else:
                    state = "known"
                    explanation = (
                        f"Consistent match to known species {pred_cls} "
                        f"(cosine_sim={cos_sim:.3f}, mahalanobis={mahal:.2f}, top1_prob={top1_p:.3f})."
                    )

            results.append(
                {
                    "triage_state": state,
                    "quality_status": qa.get("status", "unknown"),
                    "predicted_known_class": pred_cls,
                    "nearest_prototype_class": proto_cls,
                    "max_cosine_sim": round(cos_sim, 4),
                    "min_mahalanobis_dist": round(mahal, 4),
                    "predictive_entropy": round(ent, 4),
                    "top1_prob": round(top1_p, 4),
                    "prob_margin": round(margin, 4),
                    "thresholds": thr.to_dict(),
                    "explanation": explanation,
                }
            )
        return results
