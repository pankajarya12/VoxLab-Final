"""Persistent CSV-backed history of analyses."""
from __future__ import annotations
import json, pathlib, time
from typing import Iterable
import pandas as pd

HIST_DIR = pathlib.Path.home() / ".voxlab"
HIST_DIR.mkdir(parents=True, exist_ok=True)
HIST_FILE = HIST_DIR / "history.csv"


def append(entry: dict) -> None:
    entry = {"ts": int(time.time()), **entry}
    df = pd.DataFrame([entry])
    if HIST_FILE.exists():
        df.to_csv(HIST_FILE, mode="a", header=False, index=False)
    else:
        df.to_csv(HIST_FILE, index=False)


def load() -> pd.DataFrame:
    if not HIST_FILE.exists():
        return pd.DataFrame()
    return pd.read_csv(HIST_FILE)


def clear() -> None:
    if HIST_FILE.exists():
        HIST_FILE.unlink()


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


def to_json_bytes(df: pd.DataFrame) -> bytes:
    return json.dumps(df.to_dict(orient="records"), indent=2).encode()
