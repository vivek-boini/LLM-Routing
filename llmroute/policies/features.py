"""Fixed-size observation vector for learned policies (same features the greedy policy uses)."""

from __future__ import annotations

import numpy as np

from llmroute.policies.base import Context

PER_MODEL = 7


def observation(ctx: Context, model_order: list[str], cost_ref: float) -> tuple[np.ndarray, np.ndarray]:
    """Returns (obs, mask). Ineligible models get zero features and mask 0."""
    slo = ctx.slo_ms_per_token
    obs = np.zeros(len(model_order) * PER_MODEL, dtype=np.float32)
    mask = np.zeros(len(model_order), dtype=bool)
    for i, name in enumerate(model_order):
        c = ctx.by_name(name)
        if c is None:
            continue
        mask[i] = True
        obs[i * PER_MODEL : (i + 1) * PER_MODEL] = [
            1.0,
            c.q,
            c.length / 500.0,
            min(c.ms_per_token / slo, 10.0),
            min(c.cost / cost_ref, 10.0),
            c.queue / 32.0,
            c.impact / 8.0,
        ]
    return obs, mask
