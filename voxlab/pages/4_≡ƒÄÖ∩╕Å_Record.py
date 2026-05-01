import streamlit as st, numpy as np
from voxlab.utils import audio, ml, viz, history

st.set_page_config(page_title="Record · VoxLab", page_icon="🎙️", layout="wide")
st.title("🎙️ Record / Upload")

tab_mic, tab_upload, tab_batch = st.tabs(["🎤 Microphone", "📁 Upload", "📚 Batch"])


def analyze(y: np.ndarray, sr: int, source: str, name: str = ""):
    feats = audio.extract_features(y, sr)
    loud = audio.compute_loudness(y)
    cls = ml.classify(feats.to_dict())
    clu = ml.cluster(feats.to_dict())
    c1, c2 = st.columns(2)
    c1.metric("Predicted", cls["label"].upper(), f"conf {cls['confidence']:.2f}")
    c2.metric("Cluster", clu["profile"])
    st.caption(f"RMS {loud['rms_dbfs']} dBFS · Peak {loud['peak_dbfs']} dBFS · "
               f"clipped {loud['clipped_ratio']*100:.1f}% · silent {loud['silence_ratio']*100:.1f}%")
    if loud["warnings"]:
        st.warning(" · ".join(loud["warnings"]))
    st.pyplot(viz.waveform_fig(y, sr))
    st.pyplot(viz.spectrogram_fig(y, sr))
    with st.expander("Features"):
        st.json(feats.to_dict())
    history.append({"source": source, "name": name, **feats.to_dict(),
                    **{f"loud_{k}": v for k, v in loud.items() if k != "warnings"},
                    "label": cls["label"], "confidence": cls["confidence"],
                    "cluster": clu["cluster"], "profile": clu["profile"]})

with tab_mic:
    secs = st.slider("Duration (seconds)", 3, 30, 5)
    if st.button("Record", type="primary"):
        try:
            with st.spinner(f"Recording {secs}s…"):
                y = audio.record_microphone(secs)
            st.audio(audio.to_wav_bytes(y), format="audio/wav")
            analyze(y, audio.SR, "mic")
        except Exception as e:
            st.error(f"Mic unavailable: {e}")
            st.info("Use the Upload tab, or run natively with libportaudio2 installed.")

with tab_upload:
    f = st.file_uploader("Audio file", type=["wav", "mp3", "m4a", "ogg", "flac"])
    if f is not None:
        speed = st.select_slider("Playback speed", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0], value=1.0)
        st.audio(f, format=f"audio/{f.name.split('.')[-1]}")
        st.caption(f"Preview speed: {speed}x (browser-side)")
        f.seek(0)
        y, sr = audio.load_audio(f)
        analyze(y, sr, "upload", f.name)

with tab_batch:
    files = st.file_uploader("Multiple audio files", type=["wav","mp3","m4a","ogg","flac"],
                             accept_multiple_files=True)
    if files and st.button("Analyze all", type="primary"):
        prog = st.progress(0.0)
        for i, f in enumerate(files, 1):
            st.markdown(f"#### {f.name}")
            f.seek(0)
            y, sr = audio.load_audio(f)
            analyze(y, sr, "batch", f.name)
            prog.progress(i / len(files))
        st.success(f"Analyzed {len(files)} files — saved to history.")
