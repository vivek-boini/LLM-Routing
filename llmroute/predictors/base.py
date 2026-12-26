"""Quality and output-length predictors.

Every predictor returns (quality, length): two dicts keyed by model name, for one prompt.
The outcome table (see llmroute.data.outcomes) stores true values as q::<model>, len::<model>
and precomputed predictions as pred_q::<model>, pred_len::<model>.
"""

from __future__ import annotations

from typing import Protocol

import pandas as pd

from llmroute.types import ModelSpec

REPEAT_SEP = "@@"


class Predictor(Protocol):
    name: str

    def predict(self, prompt: str, request_id: str | None = None) -> tuple[dict[str, float], dict[str, float]]: ...


class PriorPredictor:
    """Same answer for every prompt: the configured prior quality and a fixed length."""

    name = "prior"

    def __init__(self, models: list[ModelSpec], default_len: float = 200.0):
        self.q = {m.name: m.prior_quality for m in models}
        self.len = {m.name: default_len for m in models}

    def predict(self, prompt, request_id=None):
        return dict(self.q), dict(self.len)


class TablePredictor:
    """Looks up precomputed predictions by request id (used in simulation)."""

    def __init__(self, table: pd.DataFrame, models: list[str], q_prefix: str = "pred_q::", len_prefix: str = "pred_len::", name: str = "table"):
        missing = [c for m in models for c in (q_prefix + m, len_prefix + m) if c not in table.columns]
        if missing:
            raise KeyError(f"outcome table lacks columns {missing}")
        self.name = name
        idx = table.set_index("id")
        self._q = {m: idx[q_prefix + m].to_dict() for m in models}
        self._len = {m: idx[len_prefix + m].to_dict() for m in models}

    def predict(self, prompt, request_id=None):
        if request_id is None:
            raise ValueError("TablePredictor needs a request id")
        key = request_id.split(REPEAT_SEP, 1)[0]  # workloads that reuse a row append REPEAT_SEP + n
        return ({m: float(v[key]) for m, v in self._q.items()}, {m: float(v[key]) for m, v in self._len.items()})


class OraclePredictor(TablePredictor):
    """Uses the true outcomes: an upper bound on what any predictor can achieve."""

    def __init__(self, table: pd.DataFrame, models: list[str]):
        super().__init__(table, models, q_prefix="q::", len_prefix="len::", name="oracle")
