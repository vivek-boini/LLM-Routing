"""Synthetic outcome table for laptop development and tests (no downloads).

Each prompt has a hidden difficulty d. Model m answers correctly with probability
sigmoid(k * (ability_m - d)); its "ability" is the model's prior_quality from the profile.
Prompt text carries topic words tied to difficulty, so a kNN predictor can learn something.
Numbers produced here are NOT results; real experiments use RouterBench.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from llmroute.data.outcomes import assign_split
from llmroute.data.pii import inject_table
from llmroute.types import ModelSpec

_TOPICS = [
    ["capital", "country", "city", "flag", "river"],
    ["add", "sum", "number", "total", "count"],
    ["translate", "sentence", "word", "language", "meaning"],
    ["prove", "theorem", "integral", "derivative", "matrix"],
    ["algorithm", "complexity", "graph", "recursion", "dynamic"],
    ["quantum", "entropy", "relativity", "spectrum", "thermodynamics"],
]


def make_synthetic_outcomes(models: list[ModelSpec], n: int = 2000, seed: int = 0, pii_frac: float = 0.3, with_predictions: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    topic = rng.integers(0, len(_TOPICS), size=n)
    difficulty = np.clip(topic / (len(_TOPICS) - 1) * 0.8 + rng.normal(0, 0.1, n), 0, 1)
    rows = {"id": [f"syn-{i}" for i in range(n)]}
    prompts = []
    for i in range(n):
        words = rng.choice(_TOPICS[topic[i]], size=6)
        prompts.append(f"Question {i}: " + " ".join(words) + ". Please answer step by step.")
    rows["prompt"] = prompts
    rows["eval_name"] = [f"topic{t}" for t in topic]
    rows["in_tokens"] = [max(1, len(p) // 4) for p in prompts]
    for m in models:
        p = 1 / (1 + np.exp(-8 * (m.prior_quality - difficulty)))
        rows[f"q::{m.name}"] = (rng.random(n) < p).astype(float)
        base = 120 if m.tier == "edge" else 220
        rows[f"len::{m.name}"] = np.clip(rng.lognormal(np.log(base * (1 + difficulty)), 0.4), 8, 1024).astype(int)
        if with_predictions:
            rows[f"pred_q::{m.name}"] = np.clip(p + rng.normal(0, 0.1, n), 0, 1)
            rows[f"pred_len::{m.name}"] = np.clip(rows[f"len::{m.name}"] * rng.lognormal(0, 0.3, n), 8, 1024)
    df = pd.DataFrame(rows)
    df["split"] = assign_split(df["id"])
    if pii_frac > 0:
        df = inject_table(df, frac=pii_frac, seed=seed)
    return df
