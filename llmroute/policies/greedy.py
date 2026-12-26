"""Greedy-utility policy (the proposed method):

    U(r, m) = q̂ − α·Ĉ/cost_ref − β·max(0, L̂_tok − L)/L − γ·impact − soft-privacy penalty

where L̂_tok is the predicted average latency per output token, L the SLO, and impact the
number of running requests the new one would push over the SLO (the base paper's action-impact
idea used greedily instead of through RL).
"""

from __future__ import annotations

from llmroute.policies.base import Context, Policy


class GreedyUtility(Policy):
    def __init__(
        self,
        alpha: float = 0.3,
        beta: float = 1.0,
        cost_ref: float = 0.001,
        impact_weight: float = 0.05,
        soft_privacy_penalty: float = 0.0,
        min_utility: float | None = None,
        name: str | None = None,
    ):
        self.alpha, self.beta, self.cost_ref = alpha, beta, cost_ref
        self.impact_weight = impact_weight
        self.soft_privacy_penalty = soft_privacy_penalty
        self.min_utility = min_utility
        self.name = name or f"greedy-a{alpha:g}-b{beta:g}"
        self.last_scores: dict[str, float] = {}

    def utility(self, c, slo: float) -> float:
        u = c.q - self.alpha * c.cost / self.cost_ref
        u -= self.beta * max(0.0, c.ms_per_token - slo) / slo
        u -= self.impact_weight * c.impact
        if c.tier == "cloud" and c.sensitive and c.mode == "plain":
            u -= self.soft_privacy_penalty
        return u

    def choose(self, ctx: Context):
        self.last_scores = {c.name: self.utility(c, ctx.slo_ms_per_token) for c in ctx.candidates}
        if not self.last_scores:
            return None
        best = max(self.last_scores, key=self.last_scores.get)
        if self.min_utility is not None and self.last_scores[best] < self.min_utility:
            return None
        return best
