"""Routing gateway: an OpenAI-compatible endpoint that routes each request.

    ROUTER_PROFILE=mock uvicorn llmroute.gateway:app --port 8080         # laptop, no models
    ROUTER_PROFILE=kaggle uvicorn llmroute.gateway:app --port 8080       # edge URLs from .env tunnels

POST /v1/chat/completions  {"model": "auto", "messages": [...], "max_tokens": 256}
The response is a normal chat completion plus "x_routing" (decision, predictions, latency).

Privacy enforcement happens twice: the router's hard mask decides where the request may go, and
before any cloud call the outbound payload is checked again for every detected sensitive value.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from llmroute.backends import make_backend
from llmroute.config import REPO_ROOT, RouterConfig, load_profile
from llmroute.policies import make_policy
from llmroute.predictors.base import PriorPredictor
from llmroute.privacy.audit import leaked_values
from llmroute.privacy.detector import make_detector
from llmroute.privacy.sanitizer import PlaceholderRegistry
from llmroute.router import Router
from llmroute.state import InflightTracker, parse_vllm_metrics
from llmroute.types import RouteRequest, estimate_tokens


class ChatRequest(BaseModel):
    model: str = "auto"
    messages: list[dict]
    max_tokens: int = 256
    temperature: float = 0.0


def load_predictor(cfg: RouterConfig):
    path = Path(os.environ.get("KNN_INDEX", REPO_ROOT / "artifacts" / "knn_index.npz"))
    if path.exists():
        from llmroute.predictors.knn import KNNPredictor

        knn = KNNPredictor.load(path)
        if set(knn.models) >= set(cfg.names):
            return knn
    return PriorPredictor(cfg.models)


def create_app(profile: str | None = None, policy_name: str | None = None, backends: dict | None = None) -> FastAPI:
    cfg = load_profile(profile)
    policy = make_policy(policy_name or os.environ.get("ROUTER_POLICY", "greedy"), cfg)
    detector = make_detector(cfg.privacy.use_presidio)
    router = Router(cfg, load_predictor(cfg), policy, detector)
    tracker = InflightTracker(cfg.names)
    log_path = Path(os.environ.get("DECISION_LOG", REPO_ROOT / "logs" / "decisions.jsonl"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    state = {"backends": backends}

    async def poll_metrics():
        while True:
            for name, b in state["backends"].items():
                text = await b.metrics_text()
                if text:
                    tracker.set_external(name, parse_vllm_metrics(text))
            await asyncio.sleep(1.0)

    @asynccontextmanager
    async def lifespan(app):
        if state["backends"] is None:
            state["backends"] = {}
            for m in cfg.models:
                try:
                    state["backends"][m.name] = make_backend(m, cfg.mock_speedup)
                except (RuntimeError, ValueError) as e:  # e.g. cloud model without an API key
                    router.disabled.add(m.name)
                    print(f"[gateway] {m.name} disabled: {e}")
        task = asyncio.create_task(poll_metrics())
        yield
        task.cancel()
        for b in state["backends"].values():
            await b.aclose()

    app = FastAPI(title="LLM routing gateway", lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"ok": True, "profile": cfg.profile, "policy": policy.name, "predictor": router.predictor.name, "disabled": sorted(router.disabled)}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": "auto", "object": "model"}] + [{"id": m.name, "object": "model", "tier": m.tier} for m in cfg.models]}

    @app.get("/routing/state")
    async def routing_state():
        s = tracker.snapshot(time.time() * 1000)
        return {k: {"running": v.running, "waiting": v.waiting, "batch_tokens": v.batch_tokens, "kv_usage": v.kv_usage} for k, v in s.instances.items()}

    @app.post("/v1/chat/completions")
    async def chat(req: ChatRequest):
        rid = uuid.uuid4().hex[:12]
        now_ms = time.time() * 1000
        prompt = "\n".join(str(m.get("content", "")) for m in req.messages)
        rr = RouteRequest(rid, prompt, estimate_tokens(prompt), cfg.slo_ms_per_token, cfg.slo_base_ms)

        if req.model != "auto":  # explicit model: still subject to the privacy mask
            if req.model not in router.specs:
                raise HTTPException(400, f"unknown model {req.model}")
            if req.model in router.disabled:
                raise HTTPException(503, f"{req.model} is disabled (not configured)")
        decision = router.decide(rr, tracker.snapshot(now_ms))
        if req.model != "auto":
            if req.model not in decision.eligible:
                raise HTTPException(403, f"privacy policy forbids sending this request to {req.model}")
            decision.model, decision.mode, decision.reason = req.model, decision.eligible[req.model], "explicit-model"
        if decision.model is None:
            raise HTTPException(503, "no eligible model")
        spec = router.specs[decision.model]

        # Build the outbound messages (sanitized if required), detecting per message.
        registry = PlaceholderRegistry()
        out_msgs = []
        for m in req.messages:
            content = str(m.get("content", ""))
            if decision.mode == "sanitized":
                content = registry.sanitize(content, detector.detect(content))
            out_msgs.append({**m, "content": content})
        if spec.tier == "cloud":
            payload = " ".join(m["content"] for m in out_msgs)
            if leaked_values(payload, decision.spans if decision.mode == "sanitized" else []):
                raise HTTPException(500, "blocked: sensitive value still present in outbound payload")

        expected = decision.predicted_len.get(spec.name, 200.0)
        tpot = spec.latency.tpot_ms(0)
        tracker.start(spec.name, rid, now_ms, rr.prompt_tokens, expected, tpot)
        try:
            res = await state["backends"][spec.name].chat(out_msgs, req.max_tokens, req.temperature)
        except Exception as e:  # noqa: BLE001 - report backend failures to the client
            raise HTTPException(502, f"{spec.name} failed: {e}") from e
        finally:
            tracker.finish(spec.name, rid)
        text = registry.restore(res.text) if decision.mode == "sanitized" else res.text
        router.observe(spec.name, decision.predicted_ms_per_token.get(spec.name), res.total_ms / max(1, res.out_tokens))

        routing = {
            "request_id": rid,
            "model": spec.name,
            "tier": spec.tier,
            "mode": decision.mode,
            "sensitivity": decision.sensitivity,
            "detected": [s.type for s in decision.spans],
            "eligible": decision.eligible,
            "policy": decision.policy,
            "scores": decision.scores,
            "predicted_quality": decision.predicted_quality,
            "predicted_ms_per_token": decision.predicted_ms_per_token,
            "predicted_cost": decision.predicted_cost,
            "ttft_ms": res.ttft_ms,
            "total_ms": res.total_ms,
            "ms_per_token": res.total_ms / max(1, res.out_tokens),
            "in_tokens": res.in_tokens,
            "out_tokens": res.out_tokens,
        }
        with log_path.open("a", encoding="utf-8") as f:
            # Log types only, never the sensitive values themselves.
            f.write(json.dumps({**routing, "ts": now_ms}) + "\n")
        return {
            "id": f"chatcmpl-{rid}",
            "object": "chat.completion",
            "created": int(now_ms / 1000),
            "model": spec.served_model or spec.name,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": res.in_tokens, "completion_tokens": res.out_tokens, "total_tokens": res.in_tokens + res.out_tokens},
            "x_routing": routing,
        }

    app.state.router = router
    app.state.cfg = cfg
    return app


def __getattr__(name):  # lazy module-level `app` for `uvicorn llmroute.gateway:app`
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
