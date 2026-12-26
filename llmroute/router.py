"""The routing decision: detect -> mask -> predict -> estimate latency/cost -> policy -> enforce.

Used unchanged by the simulator and by the live gateway.
"""

from __future__ import annotations

import math

from llmroute.config import RouterConfig
from llmroute.latency.model import estimate_request, estimate_wait_ms, impact_on_running
from llmroute.policies.base import Candidate, Context, Policy
from llmroute.predictors.base import Predictor
from llmroute.privacy.detector import Detector, sensitivity
from llmroute.privacy.policy import eligibility
from llmroute.state import SystemState
from llmroute.types import Decision, ModelSpec, RouteRequest, Span


class PrivacyViolation(RuntimeError):
    pass


class Router:
    """calibration_rate > 0 enables online latency calibration: a per-model factor, updated in
    log space from completed requests (observe), that corrects the profiled model's bias under
    load (e.g. prefill interference from requests that arrive later). 0 disables it."""

    def __init__(self, cfg: RouterConfig, predictor: Predictor, policy: Policy, detector: Detector, calibration_rate: float = 0.05):
        self.cfg = cfg
        self.predictor = predictor
        self.policy = policy
        self.detector = detector
        self.specs = {m.name: m for m in cfg.models}
        self.calibration_rate = calibration_rate
        self.calib = {m.name: 1.0 for m in cfg.models}
        self.disabled: set[str] = set()  # models that are not reachable (e.g. no API key)

    def observe(self, model: str, predicted_ms_per_token: float | None, actual_ms_per_token: float) -> None:
        if not self.calibration_rate or not predicted_ms_per_token or actual_ms_per_token <= 0 or not math.isfinite(actual_ms_per_token):
            return
        ratio = min(5.0, max(0.2, actual_ms_per_token / predicted_ms_per_token))
        self.calib[model] = min(10.0, max(0.1, self.calib[model] * ratio**self.calibration_rate))

    def reset_calibration(self) -> None:
        self.calib = {m: 1.0 for m in self.calib}

    def _other_tokens(self, spec: ModelSpec, state: SystemState) -> float:
        if spec.tier != "edge" or spec.device is None:
            return 0.0
        return sum(
            state.get(o.name).batch_tokens
            for o in self.cfg.models
            if o.name != spec.name and o.tier == "edge" and o.device == spec.device
        )

    def candidate(self, spec: ModelSpec, mode: str, req: RouteRequest, q: float, length: float, state: SystemState, sensitive: bool) -> Candidate:
        p = spec.latency
        inst = state.get(spec.name)
        length = max(1.0, length)
        if spec.tier == "edge":
            other = self._other_tokens(spec, state)
            wait = estimate_wait_ms(p, inst.running, inst.waiting, spec.max_batch, req.prompt_tokens, length, inst.batch_tokens)
            e2e, mspt = estimate_request(p, req.prompt_tokens, length, inst.batch_tokens, other, wait)
            impact = impact_on_running(
                p,
                req.prompt_tokens + length / 2,
                [(r.arrival_ms, r.generated, r.expected_out) for r in inst.running_reqs],
                state.now_ms,
                req.slo_ms_per_token,
                inst.batch_tokens,
                other,
                req.slo_base_ms,
            )
            cost = spec.local_cost_per_s * (e2e / 1000.0) / max(1, inst.running + 1)
            queue = inst.running + inst.waiting
        else:
            e2e, mspt = estimate_request(p, req.prompt_tokens, length)
            impact = 0
            cost = (req.prompt_tokens * spec.price_in + length * spec.price_out) / 1e6
            queue = inst.running
        k = self.calib.get(spec.name, 1.0)
        e2e, mspt = e2e * k, mspt * k
        return Candidate(spec.name, spec.tier, mode, q, length, e2e, mspt, cost, queue, impact, sensitive)

    def decide(
        self,
        req: RouteRequest,
        state: SystemState,
        spans: list[Span] | None = None,
        true_quality: dict[str, float] | None = None,
    ) -> Decision:
        spans = self.detector.detect(req.prompt) if spans is None else spans
        s = sensitivity(spans)
        pc = self.cfg.privacy
        elig = eligibility(s, self.cfg.models, pc.mode, pc.sanitize_level1)
        elig = {k: v for k, v in elig.items() if k not in self.disabled}

        q_hat, len_hat = self.predictor.predict(req.prompt, req.request_id)
        cands = [
            self.candidate(self.specs[name], mode, req, q_hat.get(name, 0.0), len_hat.get(name, 200.0), state, s > 0)
            for name, mode in elig.items()
        ]
        ctx = Context(req, cands, req.slo_ms_per_token, true_quality, slo_base_ms=req.slo_base_ms)
        choice = self.policy.choose(ctx)

        # Enforcement lives here, outside the policy: an ineligible choice is never executed.
        reason = ""
        if choice is not None and choice not in elig:
            if pc.mode == "hard":
                raise PrivacyViolation(f"policy {self.policy.name} chose ineligible model {choice}")
            reason = "ineligible-choice"
            choice = None

        scores = getattr(self.policy, "last_scores", {}) or {}
        return Decision(
            request_id=req.request_id,
            model=choice,
            mode=elig[choice] if choice else "rejected",
            sensitivity=s,
            eligible=elig,
            scores=dict(scores),
            predicted_quality={c.name: c.q for c in cands},
            predicted_len={c.name: c.length for c in cands},
            predicted_ms_per_token={c.name: c.ms_per_token for c in cands},
            predicted_cost={c.name: c.cost for c in cands},
            spans=spans,
            policy=self.policy.name,
            reason=reason or ("no-candidate" if choice is None else ""),
        )
