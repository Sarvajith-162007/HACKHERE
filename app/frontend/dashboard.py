"""Stage 4 Streamlit Biodiversity Investigation Dashboard.

Run from repository root:
    D:\\OotyHacks\\HACKHERE\\.venv\\Scripts\\streamlit.exe run app/frontend/dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure repository root is on sys.path when launched via `streamlit run`
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.signal import spectrogram

from app.backend.data_service import InvestigationDataService
from app.backend.explanation_assistant import build_grounded_explanation
from src.training.birdnet_baseline import _safe_read_audio

st.set_page_config(
    page_title="Beyond the Canopy — Biodiversity Investigation Dashboard",
    layout="wide",
)


@st.cache_resource
def load_data_service() -> InvestigationDataService:
    return InvestigationDataService(_ROOT)


def _render_spectrogram(audio_path: Path) -> None:
    try:
        samples, sr = _safe_read_audio(audio_path)
        max_samples = min(len(samples), sr * 30)  # plot up to first 30s for speed
        freqs, times, sxx = spectrogram(samples[:max_samples], fs=sr, nperseg=1024, noverlap=512)
        sxx_db = 10.0 * np.log10(np.maximum(sxx, 1e-10))
        fig, ax = plt.subplots(figsize=(8, 2.8), dpi=110)
        mesh = ax.pcolormesh(times, freqs / 1000.0, sxx_db, shading="auto", cmap="magma")
        ax.set_ylabel("Freq (kHz)")
        ax.set_xlabel("Time (s)")
        ax.set_title(f"Spectrogram ({audio_path.name}, sr={sr} Hz)")
        fig.colorbar(mesh, ax=ax, label="dB (rel.)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    except Exception as exc:
        st.warning(f"Could not render spectrogram: {exc}")


def _render_explanation_panel(svc: InvestigationDataService, obs: dict) -> None:
    eco = svc.get_ecological_evidence(obs["observation_id"]) or {}
    exp = build_grounded_explanation(obs, eco, svc.species_profiles)
    with st.expander("Evidence-Grounded Explanation Assistant", expanded=True):
        st.markdown("**Model Interpretation (Thresholds & Triage):**")
        for line in exp["model_interpretation"]:
            st.markdown(f"- {line}")
        if exp["direct_observation_facts"]:
            st.markdown("**Direct Observation Metadata:**")
            for line in exp["direct_observation_facts"]:
                st.markdown(f"- {line}")
        if exp["ecological_context_facts"]:
            st.markdown("**Ecological Context (Observation-Level vs Species-Level):**")
            for line in exp["ecological_context_facts"]:
                st.markdown(f"- {line}")
        if exp["unavailable_evidence"]:
            st.markdown("**Unavailable / Missing Evidence:**")
            for line in exp["unavailable_evidence"]:
                st.markdown(f"- {line}")
        if exp["citations"]:
            st.caption("Sources: " + " | ".join(exp["citations"]))


def main() -> None:
    svc = load_data_service()
    overview = svc.get_overview()

    st.title("Beyond the Canopy — Biodiversity Investigation Dashboard")
    st.info(
        "**Scientific Integrity Notice:** Flagged `potentially_unfamiliar_biological` observations are "
        "candidates for expert investigation, **never** confirmed new species discoveries. "
        "Audio and visual pipelines run independently (only 1 paired observation exists in the dataset)."
    )

    tabs = st.tabs([
        "A. Overview",
        "B. Visual Investigation",
        "C. Audio Investigation",
        "D. Cluster Explorer",
        "E. Ecological Evidence",
        "F. Multimodal Paired (23)",
    ])

    # ------------------------------------------------------------------
    # Tab A: Overview
    # ------------------------------------------------------------------
    with tabs[0]:
        st.subheader("Corpus & Stage 3 Triage Overview (Held-Out Test)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Evaluated Observations", overview["total_evaluated_observations"])
        c2.metric("Visual Species Covered", overview["species_coverage"]["visual_species_count"])
        c3.metric("Audio Covered / Evaluated Spp", f"{overview['species_coverage']['audio_covered_animal_species']} / {overview['species_coverage']['audio_evaluated_sufficient_species']}")
        c4.metric("Paired Audio-Image Obs", overview["species_coverage"]["paired_audio_image_observations"])

        mod_rows = []
        for m_name, m_data in overview["modalities"].items():
            tc = m_data["test_triage_counts"]
            mod_rows.append(
                {
                    "Modality": m_name,
                    "Dim": m_data["embedding_dim"],
                    "Known": tc.get("known", 0),
                    "Uncertain Known": tc.get("uncertain_known", 0),
                    "Potentially Unfamiliar": tc.get("potentially_unfamiliar_biological", 0),
                    "Poor Quality": tc.get("poor_quality_or_noise", 0),
                    "False Unfamiliar Rate": m_data["test_false_unfamiliar_rate"],
                    "HDBSCAN Clusters": m_data["num_clusters"],
                    "Noise Points": m_data["noise_count"],
                }
            )
        st.dataframe(pd.DataFrame(mod_rows), use_container_width=True)

        st.markdown("**Dataset & Evaluation Limitations:**")
        for lim in overview["limitations"]:
            st.markdown(f"- {lim}")

    # ------------------------------------------------------------------
    # Tab B: Visual Investigation
    # ------------------------------------------------------------------
    with tabs[1]:
        st.subheader("Visual Investigation (DINOv2 384-dim)")
        col_f1, col_f2, col_f3 = st.columns(3)
        vis_mod = col_f1.selectbox("Kingdom Modality", ["visual_animals", "visual_plants"])
        vis_state = col_f2.selectbox(
            "Triage State",
            ["all", "potentially_unfamiliar_biological", "uncertain_known", "poor_quality_or_noise", "known"],
        )
        vis_items = svc.list_observations(
            modality=vis_mod,
            triage_state=None if vis_state == "all" else vis_state,
            limit=500,
        )["items"]

        if not vis_items:
            st.warning("No visual observations match the selected filter.")
        else:
            sel_id = col_f3.selectbox("Observation ID", [o["observation_id"] for o in vis_items])
            obs = svc.get_observation_detail(sel_id)
            if obs:
                left, right = st.columns([1, 1.3])
                with left:
                    img_path = svc.root / obs["media_relative_path"]
                    if obs["media_exists"] and img_path.exists():
                        st.image(str(img_path), caption=f"{obs['observation_id']} ({obs.get('width')}x{obs.get('height')})", use_container_width=True)
                    else:
                        st.error("Image file missing on disk.")
                with right:
                    st.markdown(f"**Triage State:** `{obs['triage_state']}` | **Quality:** `{obs['quality_status']}`")
                    st.markdown(f"**Predicted Known Class:** `{obs['predicted_known_class']}` (`top1_prob={obs['top1_prob']}`)")
                    st.markdown(f"**Nearest Prototype:** `{obs['nearest_prototype_class']}` | **True Label (Test):** `{obs['true_species_id']}`")
                    st.markdown(f"**HDBSCAN Cluster:** `{obs['cluster_id']}` | **Source Obs ID:** `{obs['source_observation_id']}`")
                    st.json(
                        {
                            "max_cosine_sim": obs["max_cosine_sim"],
                            "min_mahalanobis_dist": obs["min_mahalanobis_dist"],
                            "predictive_entropy": obs["predictive_entropy"],
                            "prob_margin": obs["prob_margin"],
                            "thresholds": obs["thresholds"],
                            "quality_reasons": obs["quality_reasons"],
                        }
                    )
                _render_explanation_panel(svc, obs)

    # ------------------------------------------------------------------
    # Tab C: Audio Investigation
    # ------------------------------------------------------------------
    with tabs[2]:
        st.subheader("Audio Investigation (BirdNET v3.0 1,280-dim)")
        sel_aud = None
        aud_items = svc.list_observations(modality="audio_birdnet_v3", limit=200)["items"]
        if not aud_items:
            st.warning("No evaluated audio observations found.")
        else:
            sel_aud = st.selectbox("Audio Observation ID", [o["observation_id"] for o in aud_items])
            obs = svc.get_observation_detail(sel_aud)
            if obs:
                st.markdown(
                    f"**Triage State:** `{obs['triage_state']}` | **Quality:** `{obs['quality_status']}` | "
                    f"**Model:** `{obs['model_version']}` (`{obs['embedding_dim']}-dim`)"
                )
                st.caption(obs.get("quality_note", ""))
                play_path = None
                if obs.get("derived_mp3_exists"):
                    play_path = svc.root / obs["derived_mp3_relative_path"]
                elif obs.get("media_exists"):
                    play_path = svc.root / obs["media_relative_path"]

                if play_path and play_path.exists():
                    st.audio(str(play_path))
                    _render_spectrogram(play_path)
                else:
                    st.warning("Audio file unavailable on disk.")

                c_a1, c_a2 = st.columns(2)
                with c_a1:
                    st.markdown("**Novelty & Quality Indicators:**")
                    st.json(
                        {
                            "predicted_known_class": obs["predicted_known_class"],
                            "true_species_id": obs["true_species_id"],
                            "cluster_id": obs["cluster_id"],
                            "duration_s": obs.get("duration_s"),
                            "rms": obs.get("rms"),
                            "clipping_ratio": obs.get("clipping_ratio"),
                            "max_cosine_sim": obs["max_cosine_sim"],
                            "min_mahalanobis_dist": obs["min_mahalanobis_dist"],
                            "predictive_entropy": obs["predictive_entropy"],
                            "prob_margin": obs["prob_margin"],
                        }
                    )
                with c_a2:
                    st.markdown("**BirdNET v3.0 Segment Predictions:**")
                    segs = obs.get("birdnet_segments", [])
                    if segs:
                        st.dataframe(pd.DataFrame(segs).head(25), use_container_width=True)
                    else:
                        st.info("No segment predictions above threshold for this recording.")
                _render_explanation_panel(svc, obs)

            # Stage 5: BirdNET 3.0 vs Perch v2 Model Comparison (when available)
            comp_path = svc.pm.reports_dir / "stage5_audio_model_comparison.json"
            perch_pred_path = svc.pm.reports_dir / "perch_v2_segment_predictions.csv"
            if comp_path.exists():
                import json

                comp_data = json.loads(comp_path.read_text(encoding="utf-8"))
                st.divider()
                st.subheader("Model Comparison: BirdNET 3.0 (1,280-dim) vs. Perch v2 (1,536-dim)")
                st.caption("Feature spaces are kept strictly separate. 5 low-sample species (1–3 clips) are excluded from 3-way evaluation.")
                m_rows = []
                for mk, ml in (("birdnet_v3", "BirdNET 3.0"), ("perch_v2", "Perch v2")):
                    md = comp_data["models"][mk]
                    nov = md["novelty_and_separability"]
                    m_rows.append(
                        {
                            "Model": ml,
                            "Dim": md["embedding_dim"],
                            "Test Acc": md["test_accuracy"],
                            "Macro F1": md["test_macro_f1"],
                            "Top-3 Acc": md["test_top3_accuracy"],
                            "Sep Margin (Train 4spp)": nov["separability_train_4spp"]["separability_margin"],
                            "Test Silhouette": nov["separability_test_4spp"]["silhouette_score"],
                        }
                    )
                st.dataframe(pd.DataFrame(m_rows), use_container_width=True)

                if perch_pred_path.exists() and sel_aud:
                    p_df = pd.read_csv(perch_pred_path)
                    p_sub = p_df[p_df["audio_id"] == sel_aud]
                    st.markdown(f"**Perch v2 Top Segment Predictions for `{sel_aud}`:**")
                    if not p_sub.empty:
                        st.dataframe(p_sub[["start_time_s", "end_time_s", "predicted_species", "confidence", "model_version"]].head(15), use_container_width=True)
                    else:
                        st.info("No Perch v2 segment predictions above threshold for this recording.")
                pca_cmp = svc.pm.reports_dir / "stage5_birdnet_vs_perch_pca.png"
                if pca_cmp.exists():
                    st.image(str(pca_cmp), caption="BirdNET 3.0 vs Perch v2 Training Embeddings (2D PCA, exploration only)", use_container_width=True)

    # ------------------------------------------------------------------
    # Tab D: Cluster Explorer
    # ------------------------------------------------------------------
    with tabs[3]:
        st.subheader("HDBSCAN Cluster Explorer (Independent Modalities)")
        cl_mod = st.selectbox("Select Modality", ["visual_animals", "visual_plants", "audio_birdnet_v3"])
        clusters = svc.list_clusters(modality=cl_mod)
        if clusters:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "cluster_id": c["cluster_id"],
                            "size": c["size"],
                            "mean_centroid_cosine": c["mean_centroid_cosine"],
                            "representatives": ", ".join(c["representative_observation_ids"]),
                            "species_dist": str(c["predicted_class_distribution"]),
                            "triage_dist": str(c["triage_state_distribution"]),
                        }
                        for c in clusters
                    ]
                ),
                use_container_width=True,
            )
        pca_map = {
            "visual_animals": svc.pm.reports_dir / "stage3_animals_embeddings_pca.png",
            "visual_plants": svc.pm.reports_dir / "stage3_plants_embeddings_pca.png",
            "audio_birdnet_v3": svc.pm.reports_dir / "stage3_audio_embeddings_pca.png",
        }
        pca_p = pca_map[cl_mod]
        if pca_p.exists():
            st.image(str(pca_p), caption=f"{cl_mod} — 2D PCA Projection (for exploration only; clustering used original L2 embeddings)", use_container_width=True)

    # ------------------------------------------------------------------
    # Tab E: Ecological Evidence
    # ------------------------------------------------------------------
    with tabs[4]:
        st.subheader("Ecological Evidence & Provenance Inspector")
        all_ids = [o["observation_id"] for o in svc.observations]
        eco_id = st.selectbox("Inspect Observation ID", all_ids, key="eco_obs_select")
        eco = svc.get_ecological_evidence(eco_id)
        if eco:
            st.markdown("**Direct Observation Metadata (`observation_level`):**")
            st.json(eco["direct_observation_metadata"])
            st.markdown("**Inferred Ecological Context (`observation_level` vs `species_level`):**")
            st.json(eco["inferred_ecological_context"])

    # ------------------------------------------------------------------
    # Tab F: Multimodal Paired Observations (23)
    # ------------------------------------------------------------------
    with tabs[5]:
        st.subheader("Verified Paired Multimodal Observations (Shared iNaturalist Obs ID)")
        st.info(
            "Late evidence correlation only: 23 paired observations are insufficient for early-fusion or "
            "cross-attention training. Image and audio models run independently."
        )
        paired_items = svc.list_paired_multimodal()
        if not paired_items:
            st.warning("No paired multimodal observations found.")
        else:
            sel_mm = st.selectbox(
                "Shared Observation ID",
                [p["shared_inat_observation_id"] for p in paired_items],
                format_func=lambda oid: next(
                    f"{p['shared_inat_observation_id']} — {p['scientific_name']} ({p['stage']})"
                    for p in paired_items
                    if p["shared_inat_observation_id"] == oid
                ),
            )
            p_obs = next(p for p in paired_items if p["shared_inat_observation_id"] == sel_mm)
            c_left, c_right = st.columns(2)
            with c_left:
                if p_obs["image_exists"]:
                    st.image(str(svc.root / p_obs["image_relative_path"]), caption=f"{p_obs['scientific_name']} (Image: {p_obs['image_licence']})", use_container_width=True)
                else:
                    st.warning("Image file missing.")
            with c_right:
                if p_obs["audio_exists"]:
                    aud_p = svc.root / p_obs["audio_relative_path"]
                    st.audio(str(aud_p))
                    _render_spectrogram(aud_p)
                else:
                    st.warning("Audio file missing.")
            st.markdown(f"**Attribution:** {p_obs['attribution']} | **Date:** {p_obs['observation_date']} | **Coords:** ({p_obs['latitude']}, {p_obs['longitude']})")
            st.markdown("**Independent Modality Predictions (DINOv2 / BirdNET 3.0 / Perch v2):**")
            st.json(p_obs.get("predictions", {}))
            st.markdown("**Ecological Context & Provenance:**")
            st.json(p_obs.get("ecological_evidence", {}))


if __name__ == "__main__":
    main()
