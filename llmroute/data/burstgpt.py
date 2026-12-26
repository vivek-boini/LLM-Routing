"""BurstGPT [36] arrival traces.

CSV columns (README): Timestamp, Session ID, Elapsed time, Model, Request tokens,
Response tokens, Total tokens, Log Type. Timestamp is in seconds from 0:00 of the first day.
Files: BurstGPT_1.csv (in the repo's data/ folder and in release v2.0), BurstGPT_2.csv,
BurstGPT_3.csv and *_without_fails_* variants (release v2.0).

Run on the remote machine:
    python -m llmroute.data.burstgpt --out artifacts/burstgpt_timestamps.csv.gz
The output keeps only Timestamp and token counts (a few MB), so it is small enough to copy.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import pandas as pd

URLS = [
    "https://raw.githubusercontent.com/HPMLL/BurstGPT/main/data/BurstGPT_1.csv",
    "https://github.com/HPMLL/BurstGPT/releases/download/v2.0/BurstGPT_1.csv",
]
KEEP = ["Timestamp", "Model", "Request tokens", "Response tokens", "Log Type"]


def download(dest: str | Path = "data/raw/BurstGPT_1.csv") -> Path:
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for url in URLS:
        try:
            urllib.request.urlretrieve(url, dest)
            head = dest.read_text(encoding="utf-8", errors="ignore")[:200]
            if "Timestamp" in head:
                return dest
            last = RuntimeError(f"{url} did not return the CSV (got: {head[:80]!r})")
        except Exception as e:  # noqa: BLE001 - try the next mirror
            last = e
    dest.unlink(missing_ok=True)
    raise RuntimeError(f"could not download BurstGPT; download a CSV manually from https://github.com/HPMLL/BurstGPT/releases/tag/v2.0 ({last})")


def load_trace(path: str | Path, model: str | None = None, log_type: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=lambda c: c in KEEP)
    if model:
        df = df[df["Model"] == model]
    if log_type:
        df = df[df["Log Type"] == log_type]
    return df.sort_values("Timestamp").reset_index(drop=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", help="already-downloaded BurstGPT CSV")
    ap.add_argument("--model", default=None, help="e.g. ChatGPT or GPT-4")
    ap.add_argument("--out", default="artifacts/burstgpt_timestamps.csv.gz")
    a = ap.parse_args(argv)
    df = load_trace(a.csv or download(), model=a.model)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False, compression="gzip")
    print(f"wrote {len(df)} rows to {a.out}; span {df['Timestamp'].iloc[-1] - df['Timestamp'].iloc[0]:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
