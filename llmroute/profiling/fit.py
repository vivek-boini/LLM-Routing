"""Fit latency constants from profiling CSVs and write the latency file the profile points to.

    python -m llmroute.profiling.fit --hardware kaggle-2xT4 \
        --csv artifacts/profile_edge-small.csv artifacts/profile_edge-small_bg.csv \
              artifacts/profile_edge-medium.csv artifacts/profile_cloud-mid.csv \
        --out artifacts/latency_kaggle-2xT4.json

Prefill: ttft vs input tokens at concurrency 1 (plus RTT for cloud, taken as the intercept).
Decode:  tpot vs batch tokens (and vs other-instance tokens when background rows exist).
Prints R^2 so the linear-model assumption can be checked (gap G5).
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from llmroute.latency.model import fit_decode, fit_prefill, save_latency_file
from llmroute.types import LatencyParams


def r2(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ss = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - yhat) ** 2).sum() / ss) if ss > 0 else float("nan")


def fit_one(df: pd.DataFrame, cloud: bool) -> tuple[LatencyParams, dict]:
    pre = df[df["concurrency"] == df["concurrency"].min()]
    pre = pre[pre["background_concurrency"] == 0] if "background_concurrency" in pre else pre
    a0, a1 = fit_prefill(pre["in_tokens"], pre["ttft_ms"])
    has_bg = "background_concurrency" in df and (df["background_concurrency"] > 0).any()
    other = df["other_tokens"] if has_bg else None
    b0, b1, c1 = fit_decode(df["batch_tokens"], df["tpot_ms"], other)
    jitter = float((df["e2e_ms"] / df.groupby(["concurrency", "target_in", "target_out"])["e2e_ms"].transform("mean")).std()) if cloud else 0.0
    if cloud:  # API servers batch across all their users: drop the batch term, keep the intercept
        params = LatencyParams(a0=0.0, a1=a1, b0=float(df["tpot_ms"].median()), b1=0.0, rtt_ms=a0, jitter=round(jitter, 3))
    else:
        params = LatencyParams(a0=a0, a1=a1, b0=b0, b1=b1, c1=c1)
    pred_ttft = params.rtt_ms + params.a0 + params.a1 * pre["in_tokens"]
    pred_tpot = [params.tpot_ms(b, o) for b, o in zip(df["batch_tokens"], df["other_tokens"] if has_bg else np.zeros(len(df)))]
    return params, {"r2_prefill": r2(pre["ttft_ms"], pred_ttft), "r2_decode": r2(df["tpot_ms"], pred_tpot), "rows": len(df)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--hardware", required=True)
    ap.add_argument("--cloud-names", default="cloud-mid,cloud-strong")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    df = pd.concat([pd.read_csv(p) for p in a.csv], ignore_index=True)
    if "background_concurrency" not in df:
        df["background_concurrency"] = 0
        df["other_tokens"] = 0
    if "batch_tokens" not in df:
        df["batch_tokens"] = df["concurrency"] * (df["in_tokens"] + df["out_tokens"] / 2)
    params, notes = {}, []
    for name, g in df.groupby("name"):
        p, q = fit_one(g, name in a.cloud_names.split(","))
        params[name] = p
        notes.append(f"{name}: {q}")
        print(f"{name}: {p}\n    fit quality: {q}")
    save_latency_file(a.out, a.hardware, params, "; ".join(notes))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
