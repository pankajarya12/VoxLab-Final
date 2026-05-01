"""VoxLab — Intro page (Streamlit entry)."""
import streamlit as st

st.set_page_config(page_title="VoxLab", page_icon="🎙️", layout="wide")

st.markdown(
    """
    <style>
      .neon { color:#2dd4a8; text-shadow:0 0 12px rgba(45,212,168,.6); }
      .card { background:#0f2a1f; border:1px solid #1b4332; border-radius:14px;
              padding:1rem 1.2rem; margin-bottom:.6rem; }
      .pill { display:inline-block; padding:.15rem .6rem; border-radius:999px;
              background:#1b4332; color:#73ffb8; font-size:.78rem; margin-right:.3rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("# 🎙️ <span class='neon'>VoxLab</span>", unsafe_allow_html=True)
st.caption("Voice analysis, classification & clustering — entirely local.")

c1, c2, c3 = st.columns(3)
c1.metric("Pages", "5")
c2.metric("Features extracted", "12")
c3.metric("Models", "LogReg + KMeans")

st.markdown("### What you can do")
st.markdown(
    """
    <div class='card'>
      <span class='pill'>EDA</span> Explore the synthetic voice dataset (PCA, distributions).
    </div>
    <div class='card'>
      <span class='pill'>Classify</span> Predict male/female from extracted features.
    </div>
    <div class='card'>
      <span class='pill'>Cluster</span> K-Means pitch profile (Low / Mid / High).
    </div>
    <div class='card'>
      <span class='pill'>Record</span> Live mic capture + file upload (wav/mp3/m4a/ogg/flac),
      waveform & spectrogram, loudness checks, batch mode.
    </div>
    <div class='card'>
      <span class='pill'>History</span> Persistent local history with CSV / JSON export.
    </div>
    """,
    unsafe_allow_html=True,
)

st.info("Use the sidebar to navigate. First run? Models train automatically via `run.sh`.")
