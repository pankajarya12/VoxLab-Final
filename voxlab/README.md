# 🎙️ VoxLab — Python Edition

Voice analysis, classification & clustering — Python/Streamlit port of the
[VoxLab web dashboard](https://lovable.dev/projects/35c811d2-aa5c-49b9-97e6-4a9efa24507d).

Neon-mint themed dashboard with the same pages as the web app:
**Intro · EDA · Classify · Cluster · Record/Upload · History**.

---

## 🚀 Quick start (one command)

```bash
bash run.sh
```

`run.sh` will:
1. Create a virtualenv (`.venv`) if missing
2. Check & install Python dependencies
3. Verify system deps (`ffmpeg`, `libportaudio`)
4. Train models if `models/` is empty
5. Launch Streamlit at http://localhost:8501

### Manual install (alternative)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/check_deps.py
python scripts/train_model.py        # only first time
streamlit run app.py
```

### 🐳 Docker (zero local setup)

```bash
docker compose up --build
# open http://localhost:8501
```

Or plain Docker:

```bash
docker build -t voxlab .
docker run --rm -p 8501:8501 voxlab
```

> 🎤 Microphone recording inside Docker requires host audio passthrough and is
> disabled by default. Use **Upload Audio** mode in the container, or run
> natively for live mic.

---

## 📁 Project structure

```
voxlab/
├── app.py                      # Streamlit entry (Intro page)
├── run.sh                      # One-command launcher
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .streamlit/config.toml      # Neon-mint theme
├── pages/                      # Streamlit multi-page app
│   ├── 1_📊_EDA.py
│   ├── 2_🧠_Classify.py
│   ├── 3_🎯_Cluster.py
│   ├── 4_🎙️_Record.py
│   └── 5_🗂️_History.py
├── voxlab/
│   └── utils/
│       ├── audio.py            # librosa feature extraction + loudness
│       ├── ml.py               # train/predict (LogReg + KMeans)
│       ├── history.py          # CSV-backed history + export
│       └── viz.py              # matplotlib/plotly helpers
├── scripts/
│   ├── check_deps.py           # python + system dep checker
│   ├── generate_dataset.py     # synthetic 1000-row dataset
│   └── train_model.py          # fits & saves models/*.joblib
├── data/
│   └── voices.csv              # generated on first train
├── models/                     # logreg.joblib, kmeans.joblib, scaler.joblib
└── assets/
```

---

## ✨ Features (parity with web app)

| Web app feature              | Python port              |
| ---------------------------- | ------------------------ |
| Intro / landing              | ✅ `app.py`               |
| EDA (PCA, distributions)     | ✅ `pages/1_📊_EDA.py`    |
| Manual classification form   | ✅ `pages/2_🧠_Classify.py` |
| K-Means clustering           | ✅ `pages/3_🎯_Cluster.py` |
| Live mic recording           | ✅ via `sounddevice`      |
| File upload (wav/mp3/m4a/…)  | ✅                       |
| Waveform + spectrum viz      | ✅ matplotlib/plotly     |
| Loudness / clipping checks   | ✅                       |
| Batch analyze multiple files | ✅                       |
| Persistent history           | ✅ CSV in `~/.voxlab`    |
| Export CSV / JSON            | ✅                       |

---

## 🔧 System dependencies

| Tool         | Purpose                  | Install                          |
| ------------ | ------------------------ | -------------------------------- |
| `ffmpeg`     | MP3/M4A decoding         | `apt install ffmpeg` / `brew install ffmpeg` |
| `libportaudio2` | Microphone (sounddevice) | `apt install libportaudio2` (Linux) |

`scripts/check_deps.py` verifies both.

---

## 📜 License
MIT
