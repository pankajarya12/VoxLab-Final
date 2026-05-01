"""Plot helpers (matplotlib)."""
from __future__ import annotations
import numpy as np, librosa, librosa.display
import matplotlib.pyplot as plt

NEON = "#2dd4a8"
BG = "#0d1b2a"

def _style(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values(): s.set_color("#1b4332")
    ax.tick_params(colors="#9bf6d8")
    ax.xaxis.label.set_color("#e6fff7")
    ax.yaxis.label.set_color("#e6fff7")
    ax.title.set_color("#e6fff7")


def waveform_fig(y: np.ndarray, sr: int):
    fig, ax = plt.subplots(figsize=(8, 2.2), facecolor=BG)
    t = np.linspace(0, len(y) / sr, len(y))
    ax.plot(t, y, color=NEON, linewidth=0.6)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude"); ax.set_title("Waveform")
    _style(ax)
    fig.tight_layout()
    return fig


def spectrogram_fig(y: np.ndarray, sr: int):
    fig, ax = plt.subplots(figsize=(8, 2.6), facecolor=BG)
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    img = librosa.display.specshow(S, sr=sr, x_axis="time", y_axis="log", ax=ax, cmap="viridis")
    ax.set_title("Spectrogram (dB)")
    _style(ax)
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    fig.tight_layout()
    return fig
