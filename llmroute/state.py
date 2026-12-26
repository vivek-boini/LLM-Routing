"""System state seen by the router: per-instance queues and batch tokens.

The simulator builds SystemState directly. The gateway keeps an InflightTracker for requests it
sent itself and can merge in vLLM's own Prometheus counters (parse_vllm_metrics).
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field


@dataclass
class RunningReq:
    arrival_ms: float
    in_tokens: int
    generated: float
    expected_out: float


@dataclass
class InstanceState:
    running: int = 0
    waiting: int = 0
    batch_tokens: float = 0.0
    kv_usage: float | None = None
    running_reqs: list[RunningReq] = field(default_factory=list)


@dataclass
class SystemState:
    now_ms: float
    instances: dict[str, InstanceState]

    def get(self, name: str) -> InstanceState:
        return self.instances.get(name) or InstanceState()


class InflightTracker:
    """Thread-safe record of requests the gateway has in flight, per model."""

    def __init__(self, model_names: list[str]):
        self._lock = threading.Lock()
        self._reqs: dict[str, dict[str, RunningReq]] = {m: {} for m in model_names}
        self._tpot_ms: dict[str, float] = {m: 20.0 for m in model_names}
        self._external: dict[str, dict[str, float]] = {}

    def start(self, model: str, req_id: str, now_ms: float, in_tokens: int, expected_out: float, tpot_ms: float) -> None:
        with self._lock:
            self._reqs[model][req_id] = RunningReq(now_ms, in_tokens, 0.0, expected_out)
            self._tpot_ms[model] = tpot_ms

    def finish(self, model: str, req_id: str) -> None:
        with self._lock:
            self._reqs[model].pop(req_id, None)

    def set_external(self, model: str, metrics: dict[str, float]) -> None:
        with self._lock:
            self._external[model] = metrics

    def snapshot(self, now_ms: float) -> SystemState:
        with self._lock:
            out: dict[str, InstanceState] = {}
            for model, reqs in self._reqs.items():
                tpot = max(self._tpot_ms.get(model, 20.0), 1e-3)
                running = []
                for r in reqs.values():
                    gen = min(r.expected_out, max(0.0, (now_ms - r.arrival_ms) / tpot))
                    running.append(RunningReq(r.arrival_ms, r.in_tokens, gen, r.expected_out))
                st = InstanceState(
                    running=len(running),
                    waiting=0,
                    batch_tokens=sum(r.in_tokens + r.generated for r in running),
                    running_reqs=running,
                )
                ext = self._external.get(model)
                if ext:  # the server's own counters include traffic that bypassed the gateway
                    st.running = max(st.running, int(ext.get("running", 0)))
                    st.waiting = int(ext.get("waiting", 0))
                    st.kv_usage = ext.get("kv_usage")
                out[model] = st
            return SystemState(now_ms=now_ms, instances=out)


_METRIC_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)")


def parse_vllm_metrics(text: str) -> dict[str, float]:
    """Extract running/waiting/kv-usage from a vLLM /metrics page (summed over label sets).

    Newer vLLM names the KV gauge vllm:kv_cache_usage_perc; older ones vllm:gpu_cache_usage_perc.
    """
    sums: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _METRIC_LINE.match(line)
        if m:
            try:
                sums[m.group(1)] = sums.get(m.group(1), 0.0) + float(m.group(3))
            except ValueError:
                continue
    out = {
        "running": sums.get("vllm:num_requests_running", 0.0),
        "waiting": sums.get("vllm:num_requests_waiting", 0.0),
    }
    kv = sums.get("vllm:kv_cache_usage_perc", sums.get("vllm:gpu_cache_usage_perc"))
    if kv is not None:
        out["kv_usage"] = kv
    return out
