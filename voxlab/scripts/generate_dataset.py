"""Generate synthetic voice-feature dataset (1000 rows)."""
from __future__ import annotations
import numpy as np, pandas as pd, pathlib

rng = np.random.default_rng(42)
N = 1000
half = N // 2

def gen(label: str, f0_mean: float, f0_std: float):
    f0 = rng.normal(f0_mean, f0_std, half).clip(60, 400)
    rms = rng.normal(0.12, 0.04, half).clip(0.01, 0.5)
    zcr = rng.normal(0.08 if label == "male" else 0.11, 0.02, half).clip(0.01, 0.3)
    centroid = rng.normal(1800 if label == "male" else 2600, 350, half).clip(500, 5000)
    bandwidth = rng.normal(1500, 300, half).clip(400, 4000)
    rolloff = centroid + rng.normal(800, 200, half)
    flatness = rng.normal(0.25, 0.07, half).clip(0.05, 0.8)
    contrast = rng.normal(20, 4, half).clip(5, 40)
    mfcc = rng.normal(0, 8, (half, 4))
    return pd.DataFrame({
        "f0": f0, "rms": rms, "zcr": zcr,
        "centroid": centroid, "bandwidth": bandwidth, "rolloff": rolloff,
        "flatness": flatness, "contrast": contrast,
        "mfcc1": mfcc[:, 0], "mfcc2": mfcc[:, 1],
        "mfcc3": mfcc[:, 2], "mfcc4": mfcc[:, 3],
        "label": label,
    })

df = pd.concat([gen("male", 120, 20), gen("female", 220, 25)], ignore_index=True)
df = df.sample(frac=1, random_state=0).reset_index(drop=True)

out = pathlib.Path(__file__).resolve().parents[1] / "data" / "voices.csv"
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
print(f"Wrote {len(df)} rows -> {out}")
