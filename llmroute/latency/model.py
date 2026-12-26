"""Latency estimation and fitting (the "action impact estimator" of the base paper, extended
with a cross-instance term for edge instances that share one GPU)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from llmroute.types import LatencyParams, deadline_ms


def estimate_wait_ms(
    params: LatencyParams,
    running: int,
    waiting: int,
    max_batch: int,
    mean_in_tokens: float,
    mean_out_tokens: float,
    batch_tokens: float,
) -> float:
    """Rough queueing delay: if the batch is full, a new request waits for slots to free up."""
    excess = running + waiting + 1 - max_batch
    if excess <= 0:
        return 0.0
    service_ms = params.prefill_ms(mean_in_tokens) + mean_out_tokens * params.tpot_ms(batch_tokens)
    # A full batch frees about max_batch slots per service time.
    return excess * service_ms / max(1, max_batch)


def estimate_request(
    params: LatencyParams,
    in_tokens: float,
    out_tokens: float,
    batch_tokens: float = 0.0,
    other_tokens: float = 0.0,
    wait_ms: float = 0.0,
) -> tuple[float, float]:
    """Predicted (end-to-end ms, average ms per output token) for a new request.

    The request's own tokens join the batch: its prompt plus, on average, half its output.
    """
    out_tokens = max(1.0, float(out_tokens))
    bt = batch_tokens + in_tokens + out_tokens / 2.0
    e2e = params.rtt_ms + wait_ms + params.prefill_ms(in_tokens) + out_tokens * params.tpot_ms(bt, other_tokens)
    return e2e, e2e / out_tokens


def impact_on_running(
    params: LatencyParams,
    added_tokens: float,
    running: list[tuple[float, int, float]],
    now_ms: float,
    slo_ms_per_token: float,
    batch_tokens: float,
    other_tokens: float = 0.0,
    slo_base_ms: float = 0.0,
) -> int:
    """Number of running requests predicted to miss their deadline after a new request joins.

    running: list of (arrival_ms, generated_tokens, expected_total_out_tokens).
    """
    if not running:
        return 0
    new_tpot = params.tpot_ms(batch_tokens + added_tokens, other_tokens)
    hits = 0
    for arrival_ms, generated, expected in running:
        remaining = max(0.0, expected - generated)
        finish = now_ms + remaining * new_tpot
        if finish - arrival_ms > deadline_ms(expected, slo_ms_per_token, slo_base_ms):
            hits += 1
    return hits


def _lstsq(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef


def fit_prefill(in_tokens, ttft_ms) -> tuple[float, float]:
    """Fit ttft = a0 + a1 * in_tokens. Use rows measured at low concurrency."""
    x = np.asarray(in_tokens, dtype=float)
    y = np.asarray(ttft_ms, dtype=float)
    a0, a1 = _lstsq(np.column_stack([np.ones_like(x), x]), y)
    return float(max(a0, 0.0)), float(max(a1, 0.0))


def fit_decode(batch_tokens, tpot_ms, other_tokens=None) -> tuple[float, float, float]:
    """Fit tpot = b0 + b1 * batch_tokens (+ c1 * other_tokens if given)."""
    b = np.asarray(batch_tokens, dtype=float)
    y = np.asarray(tpot_ms, dtype=float)
    if other_tokens is None or np.allclose(np.asarray(other_tokens, dtype=float), 0):
        b0, b1 = _lstsq(np.column_stack([np.ones_like(b), b]), y)
        return float(max(b0, 0.0)), float(max(b1, 0.0)), 0.0
    o = np.asarray(other_tokens, dtype=float)
    b0, b1, c1 = _lstsq(np.column_stack([np.ones_like(b), b, o]), y)
    return float(max(b0, 0.0)), float(max(b1, 0.0)), float(max(c1, 0.0))


def save_latency_file(path: str | Path, hardware: str, params: dict[str, LatencyParams], notes: str = "") -> None:
    data = {"hardware": hardware, "notes": notes, "models": {k: asdict(v) for k, v in params.items()}}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
