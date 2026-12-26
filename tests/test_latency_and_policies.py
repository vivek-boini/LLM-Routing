import numpy as np

from llmroute.config import load_profile
from llmroute.latency.model import estimate_request, fit_decode, fit_prefill
from llmroute.policies import GreedyUtility, QualityOnly, ThresholdRouter, make_policy
from llmroute.policies.base import Candidate, Context
from llmroute.types import LatencyParams, RouteRequest


def test_fit_recovers_parameters():
    rng = np.random.default_rng(0)
    x = rng.integers(64, 4096, 200)
    a0, a1 = fit_prefill(x, 20 + 0.1 * x + rng.normal(0, 1, 200))
    assert abs(a0 - 20) < 2 and abs(a1 - 0.1) < 0.005
    b = rng.integers(0, 50000, 300)
    o = rng.integers(0, 50000, 300)
    b0, b1, c1 = fit_decode(b, 10 + 0.001 * b + 0.0005 * o + rng.normal(0, 0.1, 300), o)
    assert abs(b0 - 10) < 0.5 and abs(b1 - 0.001) < 1e-4 and abs(c1 - 0.0005) < 1e-4


def test_latency_grows_with_load():
    p = LatencyParams(a0=20, a1=0.1, b0=10, b1=0.002, c1=0.001)
    _, idle = estimate_request(p, 500, 200)
    _, busy = estimate_request(p, 500, 200, batch_tokens=20000)
    _, shared = estimate_request(p, 500, 200, batch_tokens=20000, other_tokens=20000)
    assert idle < busy < shared


def cand(name, tier, q, mspt, cost, queue=0, impact=0):
    return Candidate(name, tier, "plain", q, 200, mspt * 200, mspt, cost, queue, impact)


def ctx(cands, slo=50):
    return Context(RouteRequest("r", "x", 10, slo), cands, slo)


def test_greedy_prefers_cheap_edge_when_quality_close():
    c = ctx([cand("edge", "edge", 0.70, 20, 0.00001), cand("cloud", "cloud", 0.75, 20, 0.005)])
    assert GreedyUtility(alpha=0.3, cost_ref=0.001).choose(c) == "edge"
    assert QualityOnly().choose(c) == "cloud"


def test_greedy_avoids_overloaded_edge():
    c = ctx([cand("edge", "edge", 0.75, 200, 0.00001, queue=40, impact=10), cand("cloud", "cloud", 0.75, 20, 0.0005)])
    assert GreedyUtility().choose(c) == "cloud"


def test_threshold_router():
    c = ctx([cand("edge", "edge", 0.6, 20, 0), cand("cloud", "cloud", 0.8, 20, 0.01)])
    assert ThresholdRouter(0.1).choose(c) == "cloud"
    assert ThresholdRouter(0.3).choose(c) == "edge"


def test_all_named_policies_build():
    cfg = load_profile("mock", use_dotenv=False)
    for name in ["greedy", "greedy-no-load", "greedy-no-cost", "always-edge", "always-cloud", "random", "round-robin", "jsq", "quality-only", "fused", "threshold-0.2", "always:edge-small"]:
        assert make_policy(name, cfg).choose(ctx([cand("edge-small", "edge", 0.5, 20, 0)])) == "edge-small"
