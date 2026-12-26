"""Policy interface. A policy sees only the candidates that passed the privacy mask, already
annotated with predicted quality, length, latency and cost. The same objects are used in the
simulator and in the live gateway, so a policy behaves identically in both."""

from __future__ import annotations

from dataclasses import dataclass, field

from llmroute.types import RouteRequest, Tier, deadline_ms


@dataclass
class Candidate:
    name: str
    tier: Tier
    mode: str  # "plain" | "sanitized"
    q: float  # predicted quality in [0, 1]
    length: float  # predicted output tokens
    e2e_ms: float  # predicted end-to-end latency
    ms_per_token: float  # predicted average latency per output token (base paper's latency)
    cost: float  # predicted USD
    queue: int  # running + waiting on this instance (0 for cloud)
    impact: int  # running requests predicted to miss the SLO if this request joins
    sensitive: bool = False  # request is sensitive (only reaches a cloud candidate under soft/off privacy)


@dataclass
class Context:
    request: RouteRequest
    candidates: list[Candidate]
    slo_ms_per_token: float
    true_quality: dict[str, float] | None = None  # only for the offline oracle
    extra: dict = field(default_factory=dict)
    slo_base_ms: float = 0.0

    def by_name(self, name: str) -> Candidate | None:
        return next((c for c in self.candidates if c.name == name), None)

    def deadline(self, c: Candidate) -> float:
        return deadline_ms(c.length, self.slo_ms_per_token, self.slo_base_ms)


class Policy:
    name = "policy"

    def choose(self, ctx: Context) -> str | None:  # None = reject
        raise NotImplementedError

    def reset(self) -> None:
        """Called at the start of each simulation run."""
