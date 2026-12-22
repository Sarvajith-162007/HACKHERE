"""Beyond the Canopy — Multimodal Biodiversity Discovery Demo (Streamlit)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.backend.inference import BiodiversityPredictor

st.set_page_config(page_title="Beyond the Canopy — HACKHERE", page_icon="🌿", layout="wide")
st.title("Beyond the Canopy — Multimodal Biodiversity Discovery")
st.caption("OOTY HACKS 2026 • Mission 02 • Image + Bioacoustic Audio + Open-Set Unknown Rejection + Ecological Knowledge")


@st.cache_resource
def load_predictor() -> BiodiversityPredictor:
    return BiodiversityPredictor()


pred = load_predictor()
tab_img, tab_aud, tab_metrics, tab_data = st.tabs([
    "📷 Image Recognition", "🔊 Bioacoustic Audio", "📊 Evaluation Metrics", "🌍 Dataset Coverage",
])

with tab_img:
    up = st.file_uploader("Upload a wildlife, plant, or camera-trap image", type=["jpg", "jpeg", "png", "webp"])
    if up is not None:
        img = Image.open(up)
        col1, col2 = st.columns([1, 1.3])
        col1.image(img, caption="Uploaded observation", use_container_width=True)
        with col2:
            res = pred.predict_image(img)
            if res["status"] == "UNKNOWN_OR_LOW_CONFIDENCE":
                st.warning(f"⚠️ **UNKNOWN / LOW-CONFIDENCE OBSERVATION** (top-1 confidence `{res['top1_confidence']*100:.1f}%` < threshold `{res['rejection_threshold']*100:.1f}%`) — may represent an unfamiliar species or out-of-distribution image.")
            else:
                top = res["predictions"][0]
                st.success(f"✅ **{top['common_name']}** (*{top['scientific_name']}*) — `{top['confidence']*100:.1f}%` confidence")
            st.subheader("Top-3 Predictions")
            st.dataframe(res["predictions"], use_container_width=True)
            prof = res.get("ecological_profile") or {}
            if prof:
                st.subheader("Ecological & Taxonomic Context")
                if prof.get("taxonomy"):
                    st.write("**Taxonomy:**", prof["taxonomy"])
                if prof.get("globi_interactions"):
                    st.write(f"**GloBI documented interactions:** `{prof['globi_interactions']}`")
                if prof.get("summary"):
                    st.write(prof["summary"])
                if prof.get("source_url"):
                    st.caption(f"Source: {prof['source_url']} ({prof.get('licence', '')})")

with tab_aud:
    aup = st.file_uploader("Upload an animal call or forest ambience recording", type=["wav", "mp3", "ogg", "m4a", "flac"])
    if aup is not None:
        with tempfile.NamedTemporaryFile(suffix=Path(aup.name).suffix, delete=False) as tf:
            tf.write(aup.read())
            tmp_p = Path(tf.name)
        st.audio(str(tmp_p))
        ares = pred.predict_audio(tmp_p)
        if ares["status"] == "ENVIRONMENT_BACKGROUND":
            st.info(f"🌳 **ENVIRONMENTAL BACKGROUND AUDIO** (`{ares['predictions'][0]['confidence']*100:.1f}%`)")
        elif ares["status"] == "LOW_CONFIDENCE":
            st.warning(f"⚠️ **LOW-CONFIDENCE SOUND** — top candidate: `{ares['predictions'][0]['label']}` (`{ares['predictions'][0]['confidence']*100:.1f}%`)")
        else:
            st.success(f"✅ **{ares['predictions'][0]['label']}** — `{ares['predictions'][0]['confidence']*100:.1f}%`")
        st.dataframe(ares["predictions"], use_container_width=True)
        tmp_p.unlink(missing_ok=True)

with tab_metrics:
    for exp_name in ("unified", "animals", "plants", "audio"):
        mp = ROOT / "experiments" / exp_name / "metrics.json"
        if mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))
            tm = m["test_metrics"]
            st.subheader(f"{exp_name.upper()} — {m['backbone']}")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Top-1 Acc", f"{tm['top1_accuracy']*100:.2f}%")
            c2.metric("Top-3 Acc", f"{tm['top3_accuracy']*100:.2f}%")
            c3.metric("Macro F1", f"{tm['macro_f1']*100:.2f}%")
            os_auroc = m.get("open_set_unknown_rejection", {}).get("auroc_known_vs_unknown")
            c4.metric("Open-Set AUROC", f"{os_auroc:.4f}" if os_auroc else "n/a")
            cm_img = ROOT / "experiments" / exp_name / tm.get("confusion_matrix_png", "")
            if cm_img.exists():
                st.image(str(cm_img), caption=f"{exp_name} confusion matrix", width=650)

with tab_data:
    st.markdown(
        "- **Global Stage 2A Catalogue:** `11,138` accepted taxa (`41` biological groups; Western Ghats priority)\n"
        "- **Baseline Local Images (trained):** `4,245` verified CC0/CC-BY/CC-BY-SA images (`22` species)\n"
        "- **Stage 2B Staged Expansion:** `220` validated assets (`120` images across `61` new taxa / `34` groups, `70` text profiles, `5` WG endemic audio clips, `25` WildINTEL Spain camera-trap JPEGs)\n"
        "- **Bioacoustic Audio (trained):** `106` original animal recordings (`9` species) + `14` environmental background clips\n"
        "- **Geospatial Context:** Copernicus DEM (`3` tiles), Hansen GFC, SoilGrids, NASA POWER, JRC GSW (`4` layers), ESA WorldCover 10m clips"
    )
