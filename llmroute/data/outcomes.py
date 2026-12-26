"""Canonical outcome table, the one file every experiment reads.

Columns:
  id, prompt, eval_name, split ("train"/"val"/"test"), in_tokens
  q::<model>        true quality in [0, 1] of model <model> (our tier names, e.g. edge-small)
  len::<model>      true output tokens
  pred_q::<model>   predicted quality (filled by llmroute.predictors.build)
  pred_len::<model> predicted output tokens
  spans, sensitivity_true, needs_value (filled by llmroute.data.pii.inject_table)

Saved as .csv.gz so it opens anywhere without pyarrow.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd


def assign_split(ids, train: float = 0.6, val: float = 0.2) -> list[str]:
    """Deterministic split by hashing the id (stable across machines and runs)."""
    out = []
    for i in ids:
        h = int(hashlib.sha1(str(i).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        out.append("train" if h < train else "val" if h < train + val else "test")
    return out


def save(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, compression="gzip" if path.suffix == ".gz" else None)
    return path


def load(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "spans" in df.columns:
        df["spans"] = df["spans"].fillna("[]")
    df["id"] = df["id"].astype(str)
    return df


def model_names(df: pd.DataFrame) -> list[str]:
    return [c[3:] for c in df.columns if c.startswith("q::")]
