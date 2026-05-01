"""Train LogReg classifier + KMeans clusterer and persist to models/."""
from __future__ import annotations
import pathlib, joblib, subprocess, sys
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "voices.csv"
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)

if not DATA.exists():
    print("Dataset missing — generating…")
    subprocess.check_call([sys.executable, str(ROOT / "scripts" / "generate_dataset.py")])

df = pd.read_csv(DATA)
FEATURES = ["f0","rms","zcr","centroid","bandwidth","rolloff","flatness","contrast","mfcc1","mfcc2","mfcc3","mfcc4"]
X = df[FEATURES].values
y = (df["label"] == "female").astype(int).values

scaler = StandardScaler().fit(X)
Xs = scaler.transform(X)

Xtr, Xte, ytr, yte = train_test_split(Xs, y, test_size=0.2, random_state=0, stratify=y)
clf = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
acc = accuracy_score(yte, clf.predict(Xte))
print(f"Classifier accuracy: {acc:.3f}")

km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(Xs)

joblib.dump(scaler, MODELS / "scaler.joblib")
joblib.dump(clf, MODELS / "logreg.joblib")
joblib.dump(km, MODELS / "kmeans.joblib")
joblib.dump(FEATURES, MODELS / "features.joblib")
print(f"Saved models to {MODELS}/")
