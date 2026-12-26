"""Summary metrics: quality, cost, latency and leakage from the same routing decisions."""

from __future__ import annotations

import numpy as np
import pandas as pd


def summarize(records: list[dict] | pd.DataFrame) -> dict:
    df = pd.DataFrame(records)
    served = df[~df["rejected"]]
    sens = df[df["sensitivity_true"] > 0]
    pct = lambda col, q: float(np.percentile(served[col], q)) if len(served) else float("nan")  # noqa: E731
    return {
        "n": len(df),
        "rejected_rate": float(df["rejected"].mean()),
        "quality": float(df["quality"].mean()),
        "qos": float(df["qos"].mean()),
        "slo_attainment": float(df["slo_met"].mean()),
        "e2e_p50_ms": pct("e2e_ms", 50),
        "e2e_p95_ms": pct("e2e_ms", 95),
        "e2e_p99_ms": pct("e2e_ms", 99),
        "mspt_p50": pct("ms_per_token", 50),
        "mspt_p95": pct("ms_per_token", 95),
        "ttft_p50_ms": pct("ttft_ms", 50),
        "cost_total_usd": float(df["cost"].sum()),
        "cost_per_1k_usd": float(df["cost"].mean() * 1000),
        "cloud_share": float((served["tier"] == "cloud").mean()) if len(served) else 0.0,
        "sensitive_requests": int(len(sens)),
        "leak_request_rate": float((sens["n_leaked"] > 0).mean()) if len(sens) else 0.0,
        "leaked_spans": int(df["n_leaked"].sum()),
        "leaked_span_rate": float(df["n_leaked"].sum() / max(1, df["n_true_spans"].sum())),
    }
