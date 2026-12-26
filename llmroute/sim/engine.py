"""Discrete-event simulator of hybrid edge-cloud serving.

Edge instances follow iteration-level (continuous) batching as in Orca/vLLM [5], [6]:
- each iteration admits waiting requests while the batch and KV capacity allow;
- admitted requests' prefill is added to that iteration (prefill interferes with decodes, [7], [8]);
- every running request emits one token per iteration;
- iteration time = tpot(batch_tokens, other_tokens) (+ prefill), from the profiled latency model;
- other_tokens = tokens held by other instances on the same device (shared GPU, e.g. DGX Spark).
Cloud models have unlimited capacity; latency = RTT + prefill + tokens*tpot, with jitter.

Quality and output length come from the outcome table (true values), never from predictions.
"""

from __future__ import annotations

import heapq
import itertools
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from llmroute.config import RouterConfig
from llmroute.privacy.audit import leaked_after_sanitizing
from llmroute.state import InstanceState, RunningReq, SystemState
from llmroute.types import Decision, ModelSpec, Span, deadline_ms


@dataclass
class SimRequest:
    id: str
    arrival_ms: float
    prompt: str
    in_tokens: int
    true_q: dict[str, float]
    true_len: dict[str, int]
    true_spans: list[Span] = field(default_factory=list)
    detected_spans: list[Span] | None = None


@dataclass
class _Run:
    req: SimRequest
    decision: Decision
    target: int
    expected: float
    generated: int = 0
    first_token_ms: float | None = None
    busy_s: float = 0.0
    kv_need: int = 0


class _Instance:
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.running: list[_Run] = []
        self.waiting: deque[_Run] = deque()
        self.kv_used = 0
        self.active = False
        self.iter_start = 0.0

    def batch_tokens(self) -> float:
        return float(sum(r.req.in_tokens + r.generated for r in self.running))


class Simulator:
    def __init__(self, cfg: RouterConfig, seed: int = 0, max_out_tokens: int = 1024):
        self.cfg = cfg
        self.specs = {m.name: m for m in cfg.models}
        self.edge = {m.name: _Instance(m) for m in cfg.models if m.tier == "edge"}
        self.cloud_inflight = {m.name: 0 for m in cfg.models if m.tier == "cloud"}
        self.rng = np.random.default_rng(seed)
        self.max_out = max_out_tokens
        self.now = 0.0
        self._events: list = []
        self._seq = itertools.count()
        self.records: list[dict] = []
        self.completed_since_mark: list[dict] = []

    # ---------- state for the router ----------
    def state(self) -> SystemState:
        inst: dict[str, InstanceState] = {}
        for name, e in self.edge.items():
            inst[name] = InstanceState(
                running=len(e.running),
                waiting=len(e.waiting),
                batch_tokens=e.batch_tokens(),
                kv_usage=e.kv_used / max(1, e.spec.kv_capacity_tokens),
                running_reqs=[RunningReq(r.req.arrival_ms, r.req.in_tokens, r.generated, r.expected) for r in e.running],
            )
        for name, n in self.cloud_inflight.items():
            inst[name] = InstanceState(running=n)
        return SystemState(now_ms=self.now, instances=inst)

    # ---------- events ----------
    def _push(self, t: float, kind: str, payload) -> None:
        heapq.heappush(self._events, (t, next(self._seq), kind, payload))

    def _other_tokens(self, spec: ModelSpec) -> float:
        if spec.device is None:
            return 0.0
        return sum(e.batch_tokens() for n, e in self.edge.items() if n != spec.name and e.spec.device == spec.device)

    def _start_iteration(self, inst: _Instance, t: float) -> None:
        spec, p = inst.spec, inst.spec.latency
        admitted_in = 0
        while inst.waiting and len(inst.running) < spec.max_batch:
            r = inst.waiting[0]
            if inst.running and inst.kv_used + r.kv_need > spec.kv_capacity_tokens:
                break
            inst.waiting.popleft()
            inst.running.append(r)
            inst.kv_used += r.kv_need
            admitted_in += r.req.in_tokens
        if not inst.running:
            inst.active = False
            return
        dur = p.tpot_ms(inst.batch_tokens(), self._other_tokens(spec))
        if admitted_in:
            dur += p.prefill_ms(admitted_in)
        inst.active = True
        inst.iter_start = t
        self._push(t + dur, "iter", spec.name)

    def _end_iteration(self, inst: _Instance, t: float) -> None:
        dur_s = (t - inst.iter_start) / 1000.0
        share = dur_s / max(1, len(inst.running))
        still = []
        for r in inst.running:
            r.generated += 1
            r.busy_s += share
            if r.first_token_ms is None:
                r.first_token_ms = t
            if r.generated >= r.target:
                inst.kv_used -= r.kv_need
                self._complete(r, t, cost=inst.spec.local_cost_per_s * r.busy_s)
            else:
                still.append(r)
        inst.running = still
        self._start_iteration(inst, t)

    def advance_to(self, t: float) -> None:
        while self._events and self._events[0][0] <= t:
            et, _, kind, payload = heapq.heappop(self._events)
            self.now = et
            if kind == "iter":
                self._end_iteration(self.edge[payload], et)
            elif kind == "cloud":
                run, cost = payload
                self.cloud_inflight[run.decision.model] -= 1
                self._complete(run, et, cost)
        self.now = max(self.now, t)

    def drain(self) -> None:
        self.advance_to(float("inf"))

    # ---------- submissions ----------
    def submit(self, req: SimRequest, decision: Decision) -> None:
        t = self.now
        if decision.model is None:
            self._record(req, decision, t, t, t, 0, 0.0, 0.0, leaked=0, rejected=True)
            return
        spec = self.specs[decision.model]
        target = int(min(self.max_out, max(1, req.true_len[spec.name])))
        run = _Run(req, decision, target, expected=decision.predicted_len.get(spec.name, target), kv_need=req.in_tokens + target)
        if spec.tier == "edge":
            inst = self.edge[spec.name]
            inst.waiting.append(run)
            if not inst.active:
                self._start_iteration(inst, t)
        else:
            p = spec.latency
            scale = max(0.2, 1.0 + p.jitter * self.rng.standard_normal())
            first = (p.rtt_ms + p.prefill_ms(req.in_tokens)) * scale
            e2e = first + target * p.tpot_ms(0.0) * scale
            run.first_token_ms = t + first
            run.generated = target
            cost = (req.in_tokens * spec.price_in + target * spec.price_out) / 1e6
            self.cloud_inflight[spec.name] += 1
            self._push(t + e2e, "cloud", (run, cost))

    # ---------- records ----------
    def _leaked(self, run: _Run) -> int:
        spec = self.specs[run.decision.model]
        if spec.tier == "edge" or not run.req.true_spans:
            return 0
        if run.decision.mode == "sanitized":
            return len(leaked_after_sanitizing(run.req.true_spans, run.decision.spans))
        return len(run.req.true_spans)

    def _complete(self, run: _Run, t: float, cost: float) -> None:
        self._record(run.req, run.decision, run.req.arrival_ms, run.first_token_ms or t, t, run.generated, cost, run.req.true_q.get(run.decision.model, 0.0), leaked=self._leaked(run))

    def _record(self, req, decision, arrival, first, finish, out_tokens, cost, quality, leaked, rejected=False):
        e2e = finish - arrival
        mspt = e2e / max(1, out_tokens) if not rejected else float("inf")
        met = (not rejected) and e2e <= deadline_ms(out_tokens, self.cfg.slo_ms_per_token, self.cfg.slo_base_ms)
        rec = {
            "id": req.id,
            "policy": decision.policy,
            "model": decision.model,
            "tier": self.specs[decision.model].tier if decision.model else None,
            "mode": decision.mode,
            "arrival_ms": arrival,
            "ttft_ms": first - arrival,
            "e2e_ms": e2e,
            "ms_per_token": mspt,
            "in_tokens": req.in_tokens,
            "out_tokens": out_tokens,
            "quality": quality,
            "slo_met": met,
            "qos": quality * float(met),
            "cost": cost,
            "sensitivity_detected": decision.sensitivity,
            "sensitivity_true": max((s.level for s in req.true_spans), default=0),
            "n_true_spans": len(req.true_spans),
            "n_leaked": leaked,
            "rejected": rejected,
            "pred_q": decision.predicted_quality.get(decision.model) if decision.model else None,
            "pred_mspt": decision.predicted_ms_per_token.get(decision.model) if decision.model else None,
        }
        self.records.append(rec)
        self.completed_since_mark.append(rec)
