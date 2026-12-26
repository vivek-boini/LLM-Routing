"""Run simulated experiments (E2-E4 and ablations).

Laptop smoke test (synthetic outcomes, nothing downloaded):
    python -m llmroute.sim.run --profile mock --synthetic --n 300 --rates 2,6

Remote, real data:
    python -m llmroute.sim.run --profile kaggle --outcomes artifacts/outcomes.csv.gz \
        --burstgpt artifacts/burstgpt_timestamps.csv.gz --arrival both --rates 1,2,4,8 \
        --policies greedy,quality-only,jsq,threshold-0.1,fused,always-edge,always-cloud,random \
        --privacy-modes hard,soft,off --seeds 0,1,2 --out results/e3
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from llmroute.config import RouterConfig, load_profile
from llmroute.data import outcomes
from llmroute.policies import make_policy
from llmroute.predictors.base import OraclePredictor, TablePredictor
from llmroute.privacy.detector import make_detector
from llmroute.router import Router
from llmroute.sim.engine import SimRequest, Simulator
from llmroute.sim.metrics import summarize
from llmroute.sim.workload import burstgpt_arrivals, burstiness, poisson_arrivals, requests_from_table
from llmroute.types import RouteRequest


def feed_completions(router: Router, sim: Simulator) -> None:
    """Pass requests completed since the last call to the router's latency calibration."""
    for rec in sim.completed_since_mark:
        if not rec["rejected"]:
            router.observe(rec["model"], rec["pred_mspt"], rec["ms_per_token"])
    sim.completed_since_mark.clear()


def simulate(cfg: RouterConfig, router: Router, requests: list[SimRequest], seed: int = 0) -> list[dict]:
    sim = Simulator(cfg, seed=seed)
    router.policy.reset()
    router.reset_calibration()
    for r in sorted(requests, key=lambda r: r.arrival_ms):
        sim.advance_to(r.arrival_ms)
        feed_completions(router, sim)
        rr = RouteRequest(r.id, r.prompt, r.in_tokens, cfg.slo_ms_per_token, cfg.slo_base_ms)
        d = router.decide(rr, sim.state(), spans=r.detected_spans, true_quality=r.true_q)
        sim.submit(r, d)
    sim.drain()
    return sim.records


def make_predictor(name: str, table: pd.DataFrame, models: list[str]):
    if name == "oracle":
        return OraclePredictor(table, models)
    if name == "bert":
        return TablePredictor(table, models, "bert_q::", "bert_len::", name="bert")
    return TablePredictor(table, models, name="knn")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="mock")
    ap.add_argument("--outcomes", help="outcome table (.csv.gz) with pred_q::/pred_len:: columns")
    ap.add_argument("--synthetic", action="store_true", help="use a synthetic outcome table (laptop)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--burstgpt", help="BurstGPT timestamps file (from llmroute.data.burstgpt)")
    ap.add_argument("--arrival", default="poisson", choices=["poisson", "burstgpt", "both"])
    ap.add_argument("--rates", default="2,4,8", help="mean arrival rates, requests/s")
    ap.add_argument("--n", type=int, default=1000, help="requests per run")
    ap.add_argument("--policies", default="greedy,quality-only,jsq,threshold-0.1,fused,always-edge,always-cloud,random")
    ap.add_argument("--predictor", default="knn", choices=["knn", "bert", "oracle"])
    ap.add_argument("--privacy-modes", default="hard")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--out", default="results/sim")
    ap.add_argument("--save-records", action="store_true")
    ap.add_argument("--calibration-rate", type=float, default=0.05, help="online latency calibration; 0 = off (ablation)")
    ap.add_argument("--long-frac", type=float, default=None, help="share of long-answer requests (default: table as is)")
    ap.add_argument("--long-min-tokens", type=int, default=16)
    a = ap.parse_args(argv)

    base_cfg = load_profile(a.profile)
    models = base_cfg.names
    if a.synthetic:
        from llmroute.data.synthetic import make_synthetic_outcomes

        table = make_synthetic_outcomes(base_cfg.models, n=max(2000, a.n), seed=0)
    elif a.outcomes:
        table = outcomes.load(a.outcomes)
    else:
        ap.error("give --outcomes or --synthetic")
    table = table[table["split"] == a.split] if a.split else table
    predictor = make_predictor(a.predictor, table, models)
    detector = make_detector(base_cfg.privacy.use_presidio)

    arrivals_kinds = ["poisson", "burstgpt"] if a.arrival == "both" else [a.arrival]
    trace = None
    if "burstgpt" in arrivals_kinds:
        if not a.burstgpt:
            ap.error("--arrival burstgpt needs --burstgpt")
        trace = pd.read_csv(a.burstgpt)["Timestamp"].to_numpy()

    out_dir = Path(a.out) / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        for kind in arrivals_kinds:
            for rate in [float(r) for r in a.rates.split(",")]:
                rng = np.random.default_rng(seed)
                arr = poisson_arrivals(a.n, rate, rng) if kind == "poisson" else burstgpt_arrivals(trace, a.n, rate, rng)
                reqs = requests_from_table(table, models, arr, np.random.default_rng(seed + 1000), detector=detector, long_frac=a.long_frac, long_min_tokens=a.long_min_tokens)
                for pmode in a.privacy_modes.split(","):
                    cfg = dataclasses.replace(base_cfg, privacy=dataclasses.replace(base_cfg.privacy, mode=pmode))
                    for pname in a.policies.split(","):
                        policy = make_policy(pname, cfg, seed=seed)
                        router = Router(cfg, predictor, policy, detector, calibration_rate=a.calibration_rate)
                        t0 = time.perf_counter()
                        recs = simulate(cfg, router, reqs, seed=seed)
                        s = summarize(recs)
                        s.update(policy=pname, privacy=pmode, arrival=kind, rate=rate, seed=seed, burstiness=burstiness(arr), long_frac=a.long_frac, wall_s=time.perf_counter() - t0)
                        rows.append(s)
                        print(f"{kind:8s} rate={rate:<5g} seed={seed} privacy={pmode:4s} {pname:16s} q={s['quality']:.3f} qos={s['qos']:.3f} slo={s['slo_attainment']:.2f} p95={s['e2e_p95_ms']:.0f}ms cost/1k=${s['cost_per_1k_usd']:.3f} cloud={s['cloud_share']:.2f} leak={s['leak_request_rate']:.2f}")
                        if a.save_records:
                            pd.DataFrame(recs).to_csv(out_dir / f"rec_{kind}_{rate:g}_{seed}_{pmode}_{pname}.csv.gz", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "config.json").write_text(json.dumps({"args": vars(a), "profile": dataclasses.asdict(base_cfg)}, indent=2, default=str), encoding="utf-8")
    print(f"\nwrote {out_dir / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
