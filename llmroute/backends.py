"""Model backends used by the live gateway.

OpenAIBackend talks to any OpenAI-compatible /chat/completions endpoint: vLLM (Kaggle, Colab,
DGX), Groq, Gemini's OpenAI-compatible endpoint, OpenRouter, ... It streams so it can measure
time to first token. MockBackend needs nothing: it sleeps for the latency the profile predicts.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
from dataclasses import dataclass

import httpx

from llmroute.latency.model import estimate_request
from llmroute.types import ModelSpec, estimate_tokens


@dataclass
class BackendResult:
    text: str
    in_tokens: int
    out_tokens: int
    ttft_ms: float
    total_ms: float


class OpenAIBackend:
    def __init__(self, spec: ModelSpec, timeout_s: float = 120.0):
        if not spec.base_url:
            raise ValueError(f"model {spec.name} has no base_url")
        self.spec = spec
        key = os.environ.get(spec.api_key_env, "") if spec.api_key_env else os.environ.get("VLLM_API_KEY", "EMPTY")
        if spec.tier == "cloud" and spec.api_key_env and not key:
            raise RuntimeError(f"set {spec.api_key_env} for {spec.name}")
        self.client = httpx.AsyncClient(base_url=spec.base_url.rstrip("/"), headers={"Authorization": f"Bearer {key}"}, timeout=timeout_s)

    async def chat(self, messages: list[dict], max_tokens: int = 512, temperature: float = 0.0, extra: dict | None = None) -> BackendResult:
        body = {
            "model": self.spec.served_model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
            **(extra or {}),
        }
        t0 = time.perf_counter()
        ttft = None
        parts: list[str] = []
        usage = {}
        async with self.client.stream("POST", "/chat/completions", json=body) as r:
            if r.status_code >= 400:
                detail = (await r.aread()).decode(errors="ignore")[:500]
                raise RuntimeError(f"{self.spec.name}: HTTP {r.status_code}: {detail}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for ch in chunk.get("choices") or []:
                    piece = (ch.get("delta") or {}).get("content")
                    if piece:
                        if ttft is None:
                            ttft = (time.perf_counter() - t0) * 1000
                        parts.append(piece)
        total = (time.perf_counter() - t0) * 1000
        text = "".join(parts)
        prompt_text = " ".join(str(m.get("content", "")) for m in messages)
        return BackendResult(
            text=text,
            in_tokens=int(usage.get("prompt_tokens") or estimate_tokens(prompt_text)),
            out_tokens=int(usage.get("completion_tokens") or estimate_tokens(text)),
            ttft_ms=ttft if ttft is not None else total,
            total_ms=total,
        )

    async def metrics_text(self) -> str | None:
        """vLLM exposes Prometheus metrics at /metrics on the server root (not under /v1)."""
        if self.spec.tier != "edge":
            return None
        root = self.spec.base_url.rstrip("/")
        root = root[:-3] if root.endswith("/v1") else root
        try:
            r = await self.client.get(root + "/metrics", timeout=2.0)
            return r.text if r.status_code == 200 else None
        except httpx.HTTPError:
            return None

    async def aclose(self):
        await self.client.aclose()


class MockBackend:
    """Echoes a short answer after sleeping simulated_latency / speedup. Keeps placeholders from
    the prompt in the answer, so sanitize -> restore can be tested end to end."""

    def __init__(self, spec: ModelSpec, speedup: float = 50.0, seed: int = 0):
        self.spec = spec
        self.speedup = speedup
        self.rng = random.Random(seed)
        self.inflight = 0

    async def chat(self, messages, max_tokens=512, temperature=0.0, extra=None) -> BackendResult:
        prompt = " ".join(str(m.get("content", "")) for m in messages)
        in_tok = estimate_tokens(prompt)
        out_tok = max(8, min(max_tokens, int(self.rng.lognormvariate(4.5, 0.4))))
        self.inflight += 1
        try:
            p = self.spec.latency
            e2e, _ = estimate_request(p, in_tok, out_tok, batch_tokens=self.inflight * (in_tok + out_tok / 2))
            e2e *= max(0.2, 1 + p.jitter * self.rng.gauss(0, 1))
            await asyncio.sleep(e2e / 1000 / self.speedup)
        finally:
            self.inflight -= 1
        placeholders = " ".join(w for w in prompt.split() if w.startswith("[[") and w.rstrip(".,;:").endswith("]]"))
        text = f"[mock {self.spec.name}] answer to: {prompt[:80]}" + (f" (refs: {placeholders})" if placeholders else "")
        ttft = (p.rtt_ms + p.prefill_ms(in_tok)) / self.speedup
        return BackendResult(text, in_tok, out_tok, ttft, e2e / self.speedup)

    async def metrics_text(self):
        return None

    async def aclose(self):
        return None


def make_backend(spec: ModelSpec, mock_speedup: float = 50.0):
    if spec.backend == "mock":
        return MockBackend(spec, mock_speedup)
    if spec.backend == "openai":
        return OpenAIBackend(spec)
    raise ValueError(f"unknown backend {spec.backend!r} for {spec.name}")
