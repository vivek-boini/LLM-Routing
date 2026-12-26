"""Learned policy: a DQN (stable-baselines3) trained in the simulator (llmroute.sim.train_dqn).

At decision time the Q-values of ineligible models are masked out, so the privacy mask holds
even though DQN itself knows nothing about it.
"""

from __future__ import annotations

import numpy as np

from llmroute.policies.base import Context, Policy
from llmroute.policies.features import observation


class DQNPolicy(Policy):
    def __init__(self, model_path: str, model_order: list[str], cost_ref: float, name: str = "dqn"):
        from stable_baselines3 import DQN  # lazy: installed only on the remote machine

        self.model = DQN.load(model_path, device="cpu")
        self.model_order = model_order
        self.cost_ref = cost_ref
        self.name = name

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            t = torch.as_tensor(obs[None, :], dtype=torch.float32)
            return self.model.q_net(t).cpu().numpy()[0]

    def choose(self, ctx: Context):
        obs, mask = observation(ctx, self.model_order, self.cost_ref)
        if not mask.any():
            return None
        q = self.q_values(obs)
        q[~mask] = -np.inf
        return self.model_order[int(np.argmax(q))]
