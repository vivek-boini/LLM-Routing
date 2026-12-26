"""Baseline policies (review §IV and gap G3)."""

from __future__ import annotations

import random

from llmroute.policies.base import Context, Policy


def _best(cands, key):
    return max(cands, key=key).name if cands else None


class AlwaysTier(Policy):
    """Always-edge (shortest queue among edge models) or always-cloud (best predicted cloud model)."""

    def __init__(self, tier: str):
        self.tier = tier
        self.name = f"always-{tier}"

    def choose(self, ctx: Context):
        cands = [c for c in ctx.candidates if c.tier == self.tier]
        if not cands:  # e.g. always-cloud on a sensitive request: fall back to edge
            cands = ctx.candidates
        if self.tier == "edge":
            return min(cands, key=lambda c: (c.queue, -c.q)).name if cands else None
        return _best(cands, lambda c: c.q)


class AlwaysModel(Policy):
    def __init__(self, model: str):
        self.model = model
        self.name = f"always:{model}"

    def choose(self, ctx: Context):
        if ctx.by_name(self.model):
            return self.model
        return _best(ctx.candidates, lambda c: c.q)


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.rng = random.Random(seed)

    def reset(self):
        self.rng = random.Random(self.seed)

    def choose(self, ctx: Context):
        return self.rng.choice(ctx.candidates).name if ctx.candidates else None


class RoundRobin(Policy):
    name = "round-robin"

    def __init__(self):
        self.i = 0

    def reset(self):
        self.i = 0

    def choose(self, ctx: Context):
        if not ctx.candidates:
            return None
        names = sorted(c.name for c in ctx.candidates)
        self.i += 1
        return names[self.i % len(names)]


class JoinShortestQueue(Policy):
    """Classical load balancing: fewest requests in the system, ties broken by quality."""

    name = "jsq"

    def choose(self, ctx: Context):
        return min(ctx.candidates, key=lambda c: (c.queue, -c.q)).name if ctx.candidates else None


class QualityOnly(Policy):
    """Picks the highest predicted quality, ignoring load and cost (like the base paper's BERT-Router)."""

    name = "quality-only"

    def choose(self, ctx: Context):
        return _best(ctx.candidates, lambda c: c.q)


class ThresholdRouter(Policy):
    """Hybrid-LLM style [2]: stay on the best edge model unless the cloud's predicted quality gain
    exceeds a threshold."""

    def __init__(self, threshold: float = 0.1):
        self.threshold = threshold
        self.name = f"threshold-{threshold:g}"

    def choose(self, ctx: Context):
        edge = [c for c in ctx.candidates if c.tier == "edge"]
        cloud = [c for c in ctx.candidates if c.tier == "cloud"]
        if not cloud:
            return _best(edge, lambda c: c.q)
        if not edge:
            return _best(cloud, lambda c: c.q)
        be = max(edge, key=lambda c: c.q)
        bc = max(cloud, key=lambda c: c.q)
        return bc.name if bc.q - be.q > self.threshold else be.name


class FusedScore(Policy):
    """RouteBalance-style [9]: weighted quality / latency / cost, each min-max normalised across
    the candidates for this request (no SLO hinge, no impact term)."""

    def __init__(self, wq: float = 0.5, wl: float = 0.3, wc: float = 0.2):
        self.wq, self.wl, self.wc = wq, wl, wc
        self.name = f"fused-{wq:g}-{wl:g}-{wc:g}"

    @staticmethod
    def _norm(vals):
        lo, hi = min(vals), max(vals)
        return [0.0 if hi == lo else (v - lo) / (hi - lo) for v in vals]

    def choose(self, ctx: Context):
        cs = ctx.candidates
        if not cs:
            return None
        q = self._norm([c.q for c in cs])
        lat = self._norm([c.e2e_ms for c in cs])
        cost = self._norm([c.cost for c in cs])
        scores = [self.wq * a - self.wl * b - self.wc * d for a, b, d in zip(q, lat, cost)]
        return cs[max(range(len(cs)), key=scores.__getitem__)].name


class OracleQuality(Policy):
    """Offline upper bound on quality: knows the true quality of every model for this request."""

    name = "oracle-quality"

    def choose(self, ctx: Context):
        if ctx.true_quality is None:
            raise ValueError("oracle needs true_quality")
        return _best(ctx.candidates, lambda c: (ctx.true_quality.get(c.name, 0.0), -c.cost))
