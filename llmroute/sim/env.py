"""RL environment over the simulator (one step = one routing decision).

Reward follows the base paper's QoS-aware reward [8] (Eq. 16): the QoS of requests completed
since the previous decision, minus a penalty for running requests that the chosen action is
predicted to push over the latency requirement, minus the cost term so that cost matters too.

RoutingEnvCore has no dependencies; GymRoutingEnv wraps it for stable-baselines3.
"""

from __future__ import annotations

import numpy as np

from llmroute.config import RouterConfig
from llmroute.policies.base import Context, Policy
from llmroute.policies.features import PER_MODEL, observation
from llmroute.router import Router
from llmroute.sim.engine import SimRequest, Simulator
from llmroute.types import RouteRequest


class _Capture(Policy):
    """Records the candidate context instead of choosing; lets the env reuse Router."""

    name = "rl"

    def __init__(self):
        self.ctx: Context | None = None

    def choose(self, ctx):
        self.ctx = ctx
        return None


class RoutingEnvCore:
    def __init__(self, cfg: RouterConfig, predictor, detector, workloads: list[list[SimRequest]], impact_penalty: float = 0.1, invalid_penalty: float = 1.0, seed: int = 0):
        self.cfg = cfg
        self.models = cfg.names
        self.capture = _Capture()
        self.router = Router(cfg, predictor, self.capture, detector)
        self.workloads = workloads
        self.impact_penalty = impact_penalty
        self.invalid_penalty = invalid_penalty
        self.rng = np.random.default_rng(seed)
        self.obs_dim = len(self.models) * PER_MODEL
        self.n_actions = len(self.models)

    def _decide_next(self):
        r = self.reqs[self.i]
        self.sim.advance_to(r.arrival_ms)
        rr = RouteRequest(r.id, r.prompt, r.in_tokens, self.cfg.slo_ms_per_token, self.cfg.slo_base_ms)
        self.decision = self.router.decide(rr, self.sim.state(), spans=r.detected_spans)
        self.obs, self.mask = observation(self.capture.ctx, self.models, self.cfg.utility.cost_ref)

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.reqs = sorted(self.workloads[int(self.rng.integers(len(self.workloads)))], key=lambda r: r.arrival_ms)
        self.sim = Simulator(self.cfg, seed=int(self.rng.integers(1 << 30)))
        self.router.reset_calibration()
        self.i = 0
        self._decide_next()
        return self.obs.copy(), {"action_mask": self.mask.copy()}

    def step(self, action: int):
        reward = 0.0
        if not self.mask[action]:
            reward -= self.invalid_penalty
            # Fall back to the best eligible model by predicted quality; the mask always holds.
            elig = [i for i in range(self.n_actions) if self.mask[i]]
            action = max(elig, key=lambda i: self.capture.ctx.by_name(self.models[i]).q)
        name = self.models[action]
        cand = self.capture.ctx.by_name(name)
        d = self.decision
        d.model, d.mode = name, d.eligible[name]
        self.sim.completed_since_mark.clear()
        self.sim.submit(self.reqs[self.i], d)
        reward -= self.impact_penalty * cand.impact
        reward -= self.cfg.utility.alpha * cand.cost / self.cfg.utility.cost_ref

        self.i += 1
        done = self.i >= len(self.reqs)
        if done:
            self.sim.drain()
        else:
            self._decide_next()
        reward += sum(rec["qos"] for rec in self.sim.completed_since_mark)
        for rec in self.sim.completed_since_mark:  # same latency calibration as the other policies
            if not rec["rejected"]:
                self.router.observe(rec["model"], rec["pred_mspt"], rec["ms_per_token"])
        info = {"action_mask": self.mask.copy()}
        return self.obs.copy(), float(reward), done, False, info


def make_gym_env(core: RoutingEnvCore):
    import gymnasium as gym  # installed with the 'rl' extra

    class GymRoutingEnv(gym.Env):
        def __init__(self):
            self.core = core
            self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(core.obs_dim,), dtype=np.float32)
            self.action_space = gym.spaces.Discrete(core.n_actions)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return core.reset(seed)

        def step(self, action):
            return core.step(int(action))

    return GymRoutingEnv()
