"""Latency profiling sweep against a live OpenAI-compatible server (vLLM or a cloud API).

For each (concurrency, prompt length, output length) it fires `concurrency` streaming requests
at once and records time to first token and per-token decode time. Optional background load
on a second instance measures the cross-instance slow-down (shared GPU, e.g. DGX Spark/Colab).

Run on the remote machine, next to the vLLM servers (no tunnel latency in the numbers):
    python -m llmroute.profiling.profile --url http://localhost:8001/v1 --model Qwen/Qwen2.5-1.5B-Instruct \
        --name edge-small --out artifacts/profile_edge-small.csv
    # cross-instance: load edge-medium while profiling edge-small
    python -m llmroute.profiling.profile --url http://localhost:8001/v1 --model ... --name edge-small \
        --background-url http://localhost:8002/v1 --background-model ... --background-concurrency 8,16 \
        --out artifacts/profile_edge-small_bg.csv
    # cloud (few calls, respect free-tier limits)
    python -m llmroute.profiling.profile --url https://api.groq.com/openai/v1 --model llama-3.3-70b-versatile \
        --api-key-env CLOUD_MID_KEY --name cloud-mid --cloud --out artifacts/profile_cloud-mid.csv
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
import time
from pathlib import Path

import httpx

FILLER = "The quick brown fox jumps over the lazy dog while the router decides where to send it. "


def make_prompt(tokens: int) -> str:
    # ~20 tokens per filler sentence; ask for a long continuation so output length is controlled by max_tokens
    reps = max(1, tokens // 20)
    return (FILLER * reps) + "\nContinue this text for as long as you can."


async def one_request(client, model, prompt, max_tokens, ignore_eos):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        body["ignore_eos"] = True  # vLLM extension: always generate exactly max_tokens
    t0 = time.perf_counter()
    first = last = None
    n_chunks = 0
    usage = {}
    async with client.stream("POST", "/chat/completions", json=body) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            if any((c.get("delta") or {}).get("content") for c in chunk.get("choices") or []):
                now = time.perf_counter()
                first = first or now
                last = now
                n_chunks += 1
    end = time.perf_counter()
    out = int(usage.get("completion_tokens") or n_chunks)
    ttft = ((first or end) - t0) * 1000
    decode = ((last or end) - (first or end)) * 1000
    return {
        "in_tokens": int(usage.get("prompt_tokens") or len(prompt) // 4),
        "out_tokens": out,
        "ttft_ms": ttft,
        "tpot_ms": decode / max(1, out - 1),
        "e2e_ms": (end - t0) * 1000,
    }


async def background_load(client, model, concurrency, stop: asyncio.Event):
    async def worker():
        while not stop.is_set():
            try:
                await one_request(client, model, make_prompt(256), 256, True)
            except httpx.HTTPError:
                await asyncio.sleep(0.5)

    await asyncio.gather(*(worker() for _ in range(concurrency)))


async def sweep(a) -> list[dict]:
    key = os.environ.get(a.api_key_env, "EMPTY") if a.api_key_env else "EMPTY"
    headers = {"Authorization": f"Bearer {key}"}
    rows = []
    async with httpx.AsyncClient(base_url=a.url.rstrip("/"), headers=headers, timeout=600) as client:
        bg_client = httpx.AsyncClient(base_url=a.background_url.rstrip("/"), timeout=600) if a.background_url else None
        bg_levels = [int(x) for x in a.background_concurrency.split(",")] if bg_client else [0]
        await one_request(client, a.model, make_prompt(64), 16, not a.cloud)  # warm-up
        for bg in bg_levels:
            stop = asyncio.Event()
            bg_task = asyncio.create_task(background_load(bg_client, a.background_model, bg, stop)) if bg else None
            if bg_task:
                await asyncio.sleep(3)  # let the background batch fill
            for conc in [int(x) for x in a.concurrency.split(",")]:
                for in_len in [int(x) for x in a.prompt_tokens.split(",")]:
                    for out_len in [int(x) for x in a.output_tokens.split(",")]:
                        for rep in range(a.repeats):
                            prompt = make_prompt(in_len)
                            res = await asyncio.gather(*(one_request(client, a.model, prompt, out_len, not a.cloud) for _ in range(conc)), return_exceptions=True)
                            ok = [r for r in res if isinstance(r, dict)]
                            for r in ok:
                                r.update(name=a.name, concurrency=conc, target_in=in_len, target_out=out_len, repeat=rep, background_concurrency=bg,
                                         batch_tokens=conc * (r["in_tokens"] + r["out_tokens"] / 2), other_tokens=bg * (256 + 128))
                                rows.append(r)
                            print(f"bg={bg} conc={conc} in={in_len} out={out_len} rep={rep}: ok={len(ok)}/{conc} "
                                  f"ttft={sum(r['ttft_ms'] for r in ok) / max(1, len(ok)):.0f}ms tpot={sum(r['tpot_ms'] for r in ok) / max(1, len(ok)):.1f}ms")
                            if a.cloud:
                                await asyncio.sleep(a.cloud_pause_s)
            if bg_task:
                stop.set()
                await bg_task
        if bg_client:
            await bg_client.aclose()
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True, help="our model name, e.g. edge-small")
    ap.add_argument("--api-key-env")
    ap.add_argument("--cloud", action="store_true", help="cloud API: concurrency 1, few calls, pauses")
    ap.add_argument("--concurrency", default=None)
    ap.add_argument("--prompt-tokens", default=None)
    ap.add_argument("--output-tokens", default=None)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--cloud-pause-s", type=float, default=2.0)
    ap.add_argument("--background-url")
    ap.add_argument("--background-model")
    ap.add_argument("--background-concurrency", default="8")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cloud:
        a.concurrency = a.concurrency or "1"
        a.prompt_tokens = a.prompt_tokens or "128,1024"
        a.output_tokens = a.output_tokens or "64,256"
        a.repeats = min(a.repeats, 3)
    else:
        a.concurrency = a.concurrency or "1,2,4,8,16,32"
        a.prompt_tokens = a.prompt_tokens or "128,512,1024,2048"
        a.output_tokens = a.output_tokens or "64,256"

    rows = asyncio.run(sweep(a))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
