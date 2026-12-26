from llmroute.policies.base import Candidate, Context, Policy
from llmroute.policies.baselines import (
    AlwaysModel,
    AlwaysTier,
    FusedScore,
    JoinShortestQueue,
    OracleQuality,
    QualityOnly,
    RandomPolicy,
    RoundRobin,
    ThresholdRouter,
)
from llmroute.policies.greedy import GreedyUtility


def make_policy(name: str, cfg, **kw) -> Policy:
    """Build a policy by name. 'dqn:<path>' loads a trained DQN."""
    u = cfg.utility
    soft = cfg.privacy.soft_penalty if cfg.privacy.mode == "soft" else 0.0
    if name.startswith("dqn:"):
        from llmroute.policies.rl import DQNPolicy

        return DQNPolicy(name[4:], cfg.names, u.cost_ref)
    if name.startswith("threshold"):
        t = float(name.split("-", 1)[1]) if "-" in name else 0.1
        return ThresholdRouter(t)
    if name.startswith("always:"):
        return AlwaysModel(name.split(":", 1)[1])
    table = {
        "greedy": lambda: GreedyUtility(u.alpha, u.beta, u.cost_ref, u.impact_weight, soft, name="greedy"),
        "greedy-no-load": lambda: GreedyUtility(u.alpha, 0.0, u.cost_ref, 0.0, soft, name="greedy-no-load"),
        "greedy-no-cost": lambda: GreedyUtility(0.0, u.beta, u.cost_ref, u.impact_weight, soft, name="greedy-no-cost"),
        "always-edge": lambda: AlwaysTier("edge"),
        "always-cloud": lambda: AlwaysTier("cloud"),
        "random": lambda: RandomPolicy(kw.get("seed", 0)),
        "round-robin": RoundRobin,
        "jsq": JoinShortestQueue,
        "quality-only": QualityOnly,
        "fused": FusedScore,
        "oracle-quality": OracleQuality,
    }
    if name not in table:
        raise KeyError(f"unknown policy {name!r}; known: {sorted(table)} + threshold-<t>, always:<model>, dqn:<path>")
    return table[name]()


__all__ = [
    "AlwaysModel",
    "AlwaysTier",
    "Candidate",
    "Context",
    "FusedScore",
    "GreedyUtility",
    "JoinShortestQueue",
    "OracleQuality",
    "Policy",
    "QualityOnly",
    "RandomPolicy",
    "RoundRobin",
    "ThresholdRouter",
    "make_policy",
]
