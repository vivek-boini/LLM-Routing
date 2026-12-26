"""Train the DQN router in the simulator on the TRAIN split, then evaluate it like any other
policy with  --policies dqn:artifacts/dqn_router.zip  in llmroute.sim.run.

Run remotely (CPU is fine; the simulator, not the network, is the bottleneck):
    pip install -e ".[rl]"
    python -m llmroute.sim.train_dqn --profile kaggle --outcomes artifacts/outcomes.csv.gz \
        --burstgpt artifacts/burstgpt_timestamps.csv.gz --rates 2,4,8 --steps 200000
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from llmroute.config import load_profile
from llmroute.data import outcomes
from llmroute.predictors.base import TablePredictor
from llmroute.privacy.detector import make_detector
from llmroute.sim.env import RoutingEnvCore, make_gym_env
from llmroute.sim.workload import burstgpt_arrivals, poisson_arrivals, requests_from_table


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="kaggle")
    ap.add_argument("--outcomes")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--burstgpt")
    ap.add_argument("--rates", default="2,4,8")
    ap.add_argument("--episode-len", type=int, default=500)
    ap.add_argument("--n-workloads", type=int, default=24)
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--save", default="artifacts/dqn_router.zip")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--long-frac", type=float, default=None, help="train on the same request mix as the evaluation")
    a = ap.parse_args(argv)

    from stable_baselines3 import DQN

    cfg = load_profile(a.profile)
    if a.synthetic:
        from llmroute.data.synthetic import make_synthetic_outcomes

        table = make_synthetic_outcomes(cfg.models, n=3000)
    else:
        table = outcomes.load(a.outcomes)
    train = table[table["split"] == "train"]
    predictor = TablePredictor(train, cfg.names)
    detector = make_detector(cfg.privacy.use_presidio)
    trace = pd.read_csv(a.burstgpt)["Timestamp"].to_numpy() if a.burstgpt else None

    rng = np.random.default_rng(a.seed)
    rates = [float(r) for r in a.rates.split(",")]
    workloads = []
    for w in range(a.n_workloads):
        rate = rates[w % len(rates)]
        if trace is not None and w % 2 == 1:
            arr = burstgpt_arrivals(trace, a.episode_len, rate, rng)
        else:
            arr = poisson_arrivals(a.episode_len, rate, rng)
        workloads.append(requests_from_table(train, cfg.names, arr, rng, detector=detector, long_frac=a.long_frac))

    env = make_gym_env(RoutingEnvCore(cfg, predictor, detector, workloads, seed=a.seed))
    model = DQN("MlpPolicy", env, learning_rate=5e-4, buffer_size=100_000, learning_starts=2000, batch_size=128, gamma=0.95, target_update_interval=2000, exploration_fraction=0.3, verbose=1, seed=a.seed)
    model.learn(total_timesteps=a.steps)
    model.save(a.save)
    print(f"saved {a.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
