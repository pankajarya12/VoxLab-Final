import streamlit as st, pandas as pd, numpy as np, pathlib
import plotly.express as px
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="EDA · VoxLab", page_icon="📊", layout="wide")
st.title("📊 Exploratory Data Analysis")

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "voices.csv"
if not DATA.exists():
    st.warning("Dataset missing. Run `python scripts/train_model.py` first.")
    st.stop()

df = pd.read_csv(DATA)
st.write(f"Rows: **{len(df)}** · Columns: **{len(df.columns)}**")
st.dataframe(df.head(20), use_container_width=True)

feat = [c for c in df.columns if c != "label"]
col = st.selectbox("Distribution of feature", feat, index=feat.index("f0"))
fig = px.histogram(df, x=col, color="label", nbins=40, marginal="box",
                   color_discrete_sequence=["#2dd4a8", "#73ffb8"])
st.plotly_chart(fig, use_container_width=True)

st.subheader("PCA scatter (2D)")
X = StandardScaler().fit_transform(df[feat].values)
pcs = PCA(n_components=2).fit_transform(X)
pdf = pd.DataFrame({"PC1": pcs[:, 0], "PC2": pcs[:, 1], "label": df["label"]})
st.plotly_chart(px.scatter(pdf, x="PC1", y="PC2", color="label",
                           color_discrete_sequence=["#2dd4a8", "#73ffb8"]),
                use_container_width=True)
