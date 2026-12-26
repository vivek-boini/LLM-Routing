"""Arrival processes and request construction from an outcome table."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from llmroute.predictors.base import REPEAT_SEP
from llmroute.sim.engine import SimRequest
from llmroute.types import Span, estimate_tokens


def poisson_arrivals(n: int, rate_per_s: float, rng: np.random.Generator) -> np.ndarray:
    gaps = rng.exponential(1000.0 / rate_per_s, size=n)
    return np.cumsum(gaps)


def burstgpt_arrivals(timestamps_s: np.ndarray, n: int, rate_per_s: float, rng: np.random.Generator) -> np.ndarray:
    """Take n consecutive real inter-arrival gaps from a random window of a BurstGPT trace and
    rescale them so the mean rate equals rate_per_s. Burst shape (gap variance) is preserved."""
    ts = np.sort(np.asarray(timestamps_s, dtype=float))
    gaps = np.diff(ts)
    if len(gaps) < n:
        raise ValueError(f"trace has only {len(gaps)} gaps, need {n}")
    start = int(rng.integers(0, len(gaps) - n + 1))
    window = gaps[start : start + n]
    mean = window.mean()
    if mean <= 0:
        raise ValueError("trace window has zero mean gap")
    return np.cumsum(window * (1000.0 / rate_per_s) / mean)


def burstiness(arrivals_ms: np.ndarray) -> float:
    """Coefficient of variation of inter-arrival gaps (1 for Poisson, >1 for bursty)."""
    g = np.diff(np.concatenate([[0.0], arrivals_ms]))
    return float(g.std() / g.mean()) if g.mean() > 0 else 0.0


def parse_spans(value) -> list[Span]:
    if value is None or (isinstance(value, float) and np.isnan(value)) or value == "":
        return []
    items = json.loads(value) if isinstance(value, str) else value
    return [Span(int(d["start"]), int(d["end"]), d["type"], d["text"], int(d["level"])) for d in items]


def requests_from_table(
    table: pd.DataFrame,
    models: list[str],
    arrivals_ms: np.ndarray,
    rng: np.random.Generator,
    prompt_col: str = "prompt",
    detector=None,
    long_frac: float | None = None,
    long_min_tokens: int = 16,
) -> list[SimRequest]:
    """One request per arrival, sampling table rows without replacement (with replacement if
    there are more arrivals than rows).

    long_frac: if set, that share of requests is drawn from "long-answer" rows (median true
    output length across models >= long_min_tokens) and the rest from short-answer rows.
    RouterBench is dominated by 1-3 token multiple-choice answers, which put almost no decode
    load on a GPU; load experiments should fix the mix explicitly and report it.
    """
    n = len(arrivals_ms)
    if long_frac is None:
        replace = n > len(table)
        idx = rng.choice(len(table), size=n, replace=replace)
    else:
        med = table[[f"len::{m}" for m in models]].median(axis=1).to_numpy()
        long_rows, short_rows = np.where(med >= long_min_tokens)[0], np.where(med < long_min_tokens)[0]
        n_long = int(round(n * long_frac))
        if (n_long and not len(long_rows)) or (n - n_long and not len(short_rows)):
            raise ValueError(f"table has {len(long_rows)} long and {len(short_rows)} short rows; cannot build long_frac={long_frac}")
        parts = []
        for pool, k in ((long_rows, n_long), (short_rows, n - n_long)):
            if k:
                parts.append(rng.choice(pool, size=k, replace=k > len(pool)))
        idx = rng.permutation(np.concatenate(parts))
        replace = len(set(idx.tolist())) < n
    rows = table.iloc[idx]
    out = []
    for i, ((_, row), t) in enumerate(zip(rows.iterrows(), arrivals_ms)):
        prompt = str(row[prompt_col])
        in_tokens = int(row["in_tokens"]) if "in_tokens" in row and not pd.isna(row["in_tokens"]) else estimate_tokens(prompt)
        spans = parse_spans(row["spans"]) if "spans" in row else []
        rid = str(row["id"]) if not replace else f"{row['id']}{REPEAT_SEP}{i}"
        out.append(
            SimRequest(
                id=rid,
                arrival_ms=float(t),
                prompt=prompt,
                in_tokens=in_tokens,
                true_q={m: float(row[f"q::{m}"]) for m in models},
                true_len={m: int(max(1, row[f"len::{m}"])) for m in models},
                true_spans=spans,
                detected_spans=detector.detect(prompt) if detector is not None else None,
            )
        )
    return out
