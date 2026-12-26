"""Shared data types used by the router, the gateway and the simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Tier = Literal["edge", "cloud"]
Mode = Literal["plain", "sanitized"]


@dataclass(frozen=True)
class LatencyParams:
    """Profiled latency model of one serving instance (all times in milliseconds).

    prefill_ms = a0 + a1 * input_tokens
    tpot_ms    = b0 + b1 * batch_tokens + c1 * other_tokens
    where batch_tokens are the tokens held by requests running on this instance and
    other_tokens those held by other instances on the same device (shared GPU/bandwidth).
    Cloud models add a network round trip rtt_ms; jitter is the relative std used in simulation.
    """

    a0: float = 0.0
    a1: float = 0.0
    b0: float = 20.0
    b1: float = 0.0
    c1: float = 0.0
    rtt_ms: float = 0.0
    jitter: float = 0.0

    def prefill_ms(self, in_tokens: float) -> float:
        return self.a0 + self.a1 * in_tokens

    def tpot_ms(self, batch_tokens: float, other_tokens: float = 0.0) -> float:
        return self.b0 + self.b1 * batch_tokens + self.c1 * other_tokens


@dataclass(frozen=True)
class ModelSpec:
    name: str
    tier: Tier
    backend: str = "openai"  # "openai" (any OpenAI-compatible server: vLLM, Groq, Gemini, ...) or "mock"
    served_model: str = ""
    base_url: str | None = None
    api_key_env: str | None = None
    price_in: float = 0.0  # USD per 1M input tokens (list price)
    price_out: float = 0.0  # USD per 1M output tokens
    local_cost_per_s: float = 0.0  # USD per busy second (energy + amortized hardware), edge only
    device: str | None = None  # edge instances on the same device slow each other down
    max_batch: int = 64
    kv_capacity_tokens: int = 200_000
    quality_source: str | None = None  # RouterBench model whose logged quality stands in for this tier
    prior_quality: float = 0.5  # used when no learned predictor is available
    latency: LatencyParams = field(default_factory=LatencyParams)


@dataclass(frozen=True)
class Span:
    """A detected (or ground-truth) sensitive span in a text."""

    start: int
    end: int
    type: str
    text: str
    level: int  # 1 = can be sanitized, 2 = must stay local


@dataclass
class RouteRequest:
    request_id: str
    prompt: str
    prompt_tokens: int
    slo_ms_per_token: float


@dataclass
class Decision:
    request_id: str
    model: str | None
    mode: str  # "plain" | "sanitized" | "rejected"
    sensitivity: int
    eligible: dict[str, str]
    scores: dict[str, float] = field(default_factory=dict)
    predicted_quality: dict[str, float] = field(default_factory=dict)
    predicted_len: dict[str, float] = field(default_factory=dict)
    predicted_ms_per_token: dict[str, float] = field(default_factory=dict)
    predicted_cost: dict[str, float] = field(default_factory=dict)
    spans: list[Span] = field(default_factory=list)
    policy: str = ""
    reason: str = ""


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (~4 characters per token), used when no tokenizer is available."""
    return max(1, len(text) // 4)
