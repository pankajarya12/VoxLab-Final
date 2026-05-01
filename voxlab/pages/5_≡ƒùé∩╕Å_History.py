import streamlit as st
from voxlab.utils import history

st.set_page_config(page_title="History · VoxLab", page_icon="🗂️", layout="wide")
st.title("🗂️ History")

df = history.load()
if df.empty:
    st.info("No analyses yet. Run something in **Record** or **Classify**.")
    st.stop()

st.write(f"**{len(df)}** entries")
st.dataframe(df.tail(200), use_container_width=True)

c1, c2, c3 = st.columns(3)
c1.download_button("⬇️ CSV", history.to_csv_bytes(df), "voxlab_history.csv", "text/csv")
c2.download_button("⬇️ JSON", history.to_json_bytes(df), "voxlab_history.json", "application/json")
if c3.button("🗑️ Clear history", type="secondary"):
    history.clear()
    st.rerun()
