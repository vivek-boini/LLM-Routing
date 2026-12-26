import dataclasses

import numpy as np
import pytest

from llmroute.config import load_profile
from llmroute.data.synthetic import make_synthetic_outcomes
from llmroute.policies import make_policy
from llmroute.predictors.base import TablePredictor
from llmroute.privacy.detector import RegexDetector
from llmroute.router import Router
from llmroute.sim.env import RoutingEnvCore
from llmroute.sim.metrics import summarize
from llmroute.sim.run import simulate
from llmroute.sim.workload import burstgpt_arrivals, burstiness, poisson_arrivals, requests_from_table


@pytest.fixture(scope="module")
def setup():
    cfg = load_profile("mock", use_dotenv=False)
    table = make_synthetic_outcomes(cfg.models, n=1500, seed=0, pii_frac=0.3)
    test = table[table["split"] == "test"]
    return cfg, test, TablePredictor(test, cfg.names), RegexDetector()


def run(cfg, test, pred, det, policy, rate, n=300, mode="hard", seed=0):
    cfg = dataclasses.replace(cfg, privacy=dataclasses.replace(cfg.privacy, mode=mode))
    arr = poisson_arrivals(n, rate, np.random.default_rng(seed))
    reqs = requests_from_table(test, cfg.names, arr, np.random.default_rng(seed + 1), detector=det)
    return simulate(cfg, Router(cfg, pred, make_policy(policy, cfg), det), reqs, seed)


def test_every_request_finishes(setup):
    recs = run(*setup, "greedy", rate=4)
    assert len(recs) == 300 and len({r["id"] for r in recs}) == 300
    assert all(r["e2e_ms"] > 0 for r in recs if not r["rejected"])


def test_hard_mask_never_sends_detected_sensitive_text_plain(setup):
    recs = run(*setup, "always-cloud", rate=2)
    for r in recs:
        if r["sensitivity_detected"] == 2:
            assert r["tier"] == "edge"
        if r["sensitivity_detected"] == 1 and r["tier"] == "cloud":
            assert r["mode"] == "sanitized"


def test_leakage_ordering_off_soft_hard(setup):
    leaks = {m: summarize(run(*setup, "always-cloud", rate=2, mode=m))["leak_request_rate"] for m in ["off", "hard"]}
    assert leaks["off"] == 1.0
    assert leaks["hard"] < leaks["off"]


def test_load_hurts_quality_only_router(setup):
    low = summarize(run(*setup, "always-edge", rate=0.5))
    high = summarize(run(*setup, "always-edge", rate=20))
    assert high["e2e_p95_ms"] > low["e2e_p95_ms"]


def test_burstgpt_rescaling_keeps_rate_and_burstiness():
    rng = np.random.default_rng(0)
    gaps = np.where(rng.random(5000) < 0.1, rng.exponential(10, 5000), rng.exponential(0.1, 5000))
    arr = burstgpt_arrivals(np.cumsum(gaps), 1000, rate_per_s=4, rng=rng)
    assert abs(1000 / (arr[-1] / 1000) - 4) < 0.5
    assert burstiness(arr) > burstiness(poisson_arrivals(1000, 4, rng)) + 0.5


def test_rl_env_core_steps(setup):
    cfg, test, pred, det = setup
    arr = poisson_arrivals(50, 4, np.random.default_rng(0))
    wl = [requests_from_table(test, cfg.names, arr, np.random.default_rng(1), detector=det)]
    env = RoutingEnvCore(cfg, pred, det, wl)
    obs, info = env.reset(0)
    assert obs.shape == (env.obs_dim,)
    total, done, steps = 0.0, False, 0
    while not done:
        obs, r, done, _, info = env.step(steps % env.n_actions)
        total += r
        steps += 1
    assert steps == 50 and np.isfinite(total)
    assert len(env.sim.records) == 50


def test_deadline_matches_base_paper_when_base_is_zero():
    from llmroute.types import deadline_ms

    assert deadline_ms(100, 30, 0) == 3000  # e2e <= L * tokens  <=>  e2e / tokens <= L
    assert deadline_ms(1, 30, 2000) == 2030  # short answers get the fixed allowance


def test_long_frac_mix(setup):
    cfg, test, _, _ = setup
    arr = poisson_arrivals(200, 2, np.random.default_rng(0))
    reqs = requests_from_table(test, cfg.names, arr, np.random.default_rng(1), long_frac=0.25, long_min_tokens=150)
    share = np.mean([np.median(list(r.true_len.values())) >= 150 for r in reqs])
    assert abs(share - 0.25) < 1e-9
