"""Audio I/O + feature extraction (librosa)."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Optional
import io, numpy as np, librosa, soundfile as sf

SR = 22050

@dataclass
class Features:
    f0: float
    rms: float
    zcr: float
    centroid: float
    bandwidth: float
    rolloff: float
    flatness: float
    contrast: float
    mfcc1: float
    mfcc2: float
    mfcc3: float
    mfcc4: float

    def to_dict(self): return asdict(self)


def load_audio(file_or_bytes, sr: int = SR) -> tuple[np.ndarray, int]:
    if hasattr(file_or_bytes, "read"):
        data = file_or_bytes.read()
    elif isinstance(file_or_bytes, (bytes, bytearray)):
        data = bytes(file_or_bytes)
    else:
        y, _sr = librosa.load(str(file_or_bytes), sr=sr, mono=True)
        return y.astype(np.float32), sr
    y, _sr = librosa.load(io.BytesIO(data), sr=sr, mono=True)
    return y.astype(np.float32), sr


def extract_features(y: np.ndarray, sr: int = SR) -> Features:
    if y.size < sr // 4:
        y = np.pad(y, (0, sr // 4 - y.size))
    rms = float(np.sqrt(np.mean(y ** 2)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)))
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))
    rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)))
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))
    contrast = float(np.mean(librosa.feature.spectral_contrast(y=y, sr=sr)))
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=4)
    m = mfcc.mean(axis=1)
    try:
        f0_arr, _, _ = librosa.pyin(y, fmin=60, fmax=400, sr=sr)
        f0 = float(np.nanmean(f0_arr)) if np.any(~np.isnan(f0_arr)) else 0.0
    except Exception:
        f0 = 0.0
    return Features(
        f0=f0, rms=rms, zcr=zcr, centroid=centroid, bandwidth=bandwidth,
        rolloff=rolloff, flatness=flatness, contrast=contrast,
        mfcc1=float(m[0]), mfcc2=float(m[1]),
        mfcc3=float(m[2]), mfcc4=float(m[3]),
    )


def compute_loudness(y: np.ndarray) -> dict:
    rms = float(np.sqrt(np.mean(y ** 2)) + 1e-12)
    peak = float(np.max(np.abs(y)) + 1e-12)
    rms_dbfs = 20 * np.log10(rms)
    peak_dbfs = 20 * np.log10(peak)
    clipped = float(np.mean(np.abs(y) >= 0.99))
    silence = float(np.mean(np.abs(y) < 1e-3))
    warnings: list[str] = []
    if peak_dbfs > -1: warnings.append("Possible clipping")
    if rms_dbfs < -45: warnings.append("Very low gain")
    if silence > 0.6: warnings.append("Mostly silent")
    return {
        "rms_dbfs": round(rms_dbfs, 2),
        "peak_dbfs": round(peak_dbfs, 2),
        "clipped_ratio": round(clipped, 4),
        "silence_ratio": round(silence, 4),
        "warnings": warnings,
    }


def record_microphone(seconds: float, sr: int = SR) -> Optional[np.ndarray]:
    try:
        import sounddevice as sd  # type: ignore
    except Exception as e:
        raise RuntimeError(f"sounddevice unavailable: {e}")
    audio = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    return audio.flatten()


def to_wav_bytes(y: np.ndarray, sr: int = SR) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV")
    return buf.getvalue()
