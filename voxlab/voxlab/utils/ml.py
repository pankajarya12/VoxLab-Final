"""Load pre-trained models and run inference."""
from __future__ import annotations
import pathlib, joblib, numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"

_cache: dict = {}

def _load():
    if _cache: return _cache
    _cache["scaler"] = joblib.load(MODELS / "scaler.joblib")
    _cache["clf"] = joblib.load(MODELS / "logreg.joblib")
    _cache["km"] = joblib.load(MODELS / "kmeans.joblib")
    _cache["features"] = joblib.load(MODELS / "features.joblib")
    return _cache


def feature_vector(feat_dict: dict) -> np.ndarray:
    m = _load()
    return np.array([[feat_dict[f] for f in m["features"]]], dtype=float)


def classify(feat_dict: dict) -> dict:
    m = _load()
    x = m["scaler"].transform(feature_vector(feat_dict))
    proba = m["clf"].predict_proba(x)[0]
    label = "female" if proba[1] >= 0.5 else "male"
    return {"label": label, "confidence": float(max(proba)),
            "p_male": float(proba[0]), "p_female": float(proba[1])}


def cluster(feat_dict: dict) -> dict:
    m = _load()
    x = m["scaler"].transform(feature_vector(feat_dict))
    cid = int(m["km"].predict(x)[0])
    centers = m["km"].cluster_centers_
    f0_idx = m["features"].index("f0")
    order = np.argsort(centers[:, f0_idx])
    profile_map = {order[0]: "Low pitch", order[1]: "Mid pitch", order[2]: "High pitch"}
    return {"cluster": cid, "profile": profile_map[cid]}
