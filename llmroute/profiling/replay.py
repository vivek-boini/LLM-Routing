"""Simulator validation (gap G5): replay one workload slice live through the gateway, simulate the
same slice, and compare latency.

    # 1. gateway running against live vLLM servers (same profile, same machine as profiling)
    # 2. replay
    python -m llmroute.profiling.replay --gateway http://localhost:8080 --profile kaggle \
        --outcomes artifacts/outcomes.csv.gz --rate 2 --n 300 --out results/e5
Live requests get max_tokens equal to the outcome table's true length for the chosen model,
so live and simulated runs generate the same number of tokens.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from llmroute.config import load_profile
from llmroute.data import outcomes
from llmroute.sim.workload import poisson_arrivals


async def replay(gateway: str, rows: pd.DataFrame, arrivals_ms: np.ndarray, max_tokens: int) -> list[dict]:
    results = []
    async with httpx.AsyncClient(base_url=gateway, timeout=600) as client:
        t0 = time.perf_counter()

        async def send(row, at_ms):
            delay = at_ms / 1000 - (time.perf_counter() - t0)
            if delay > 0:
                await asyncio.sleep(delay)
            start = time.perf_counter()
            r = await client.post("/v1/chat/completions", json={"model": "auto", "messages": [{"role": "user", "content": row["prompt"]}], "max_tokens": max_tokens})
            end = time.perf_counter()
            if r.status_code != 200:
                results.append({"id": row["id"], "error": r.status_code})
                return
            x = r.json()["x_routing"]
            results.append({"id": row["id"], "model": x["model"], "e2e_ms": (end - start) * 1000, "out_tokens": x["out_tokens"], "ms_per_token": (end - start) * 1000 / max(1, x["out_tokens"]), "pred_mspt": x["predicted_ms_per_token"].get(x["model"])})

        await asyncio.gather(*(send(row, t) for (_, row), t in zip(rows.iterrows(), arrivals_ms)))
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gateway", default="http://localhost:8080")
    ap.add_argument("--profile", required=True)
    ap.add_argument("--outcomes", required=True)
    ap.add_argument("--rate", type=float, default=2.0)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/e5")
    a = ap.parse_args(argv)

    cfg = load_profile(a.profile)
    df = outcomes.load(a.outcomes)
    df = df[df["split"] == "test"].sample(n=a.n, random_state=a.seed)
    arr = poisson_arrivals(a.n, a.rate, np.random.default_rng(a.seed))
    live = pd.DataFrame(asyncio.run(replay(a.gateway, df, arr, a.max_tokens)))
    ok = live[live["error"].isna()] if "error" in live.columns else live
    summary = {
        "profile": cfg.profile,
        "hardware": cfg.hardware,
        "n_ok": int(len(ok)),
        "live_e2e_p50_ms": float(ok["e2e_ms"].median()),
        "live_e2e_p95_ms": float(ok["e2e_ms"].quantile(0.95)),
        "live_mspt_p50": float(ok["ms_per_token"].median()),
        "predicted_mspt_p50": float(ok["pred_mspt"].median()),
        "mspt_relative_error_p50": float(((ok["pred_mspt"] - ok["ms_per_token"]).abs() / ok["ms_per_token"]).median()),
    }
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    live.to_csv(out / "live_records.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("Compare with: python -m llmroute.sim.run --profile", cfg.profile, "--outcomes", a.outcomes, f"--rates {a.rate:g} --n {a.n} --policies greedy --save-records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
