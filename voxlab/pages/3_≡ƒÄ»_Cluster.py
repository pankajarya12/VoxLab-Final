import streamlit as st
from voxlab.utils import ml, history

st.set_page_config(page_title="Cluster · VoxLab", page_icon="🎯", layout="wide")
st.title("🎯 K-Means pitch profile")

defaults = dict(f0=180.0, rms=0.12, zcr=0.09, centroid=2200.0, bandwidth=1500.0,
                rolloff=3000.0, flatness=0.25, contrast=20.0,
                mfcc1=0.0, mfcc2=0.0, mfcc3=0.0, mfcc4=0.0)

cols = st.columns(3)
vals = {}
for i, (k, v) in enumerate(defaults.items()):
    vals[k] = cols[i % 3].number_input(k, value=float(v))

if st.button("Cluster", type="primary"):
    res = ml.cluster(vals)
    st.success(f"Cluster **{res['cluster']}** — {res['profile']}")
    history.append({"source": "manual_cluster", **vals, **res})
