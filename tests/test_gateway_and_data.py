import pandas as pd
from fastapi.testclient import TestClient

from llmroute.data.routerbench import build_outcomes, detect_models
from llmroute.gateway import create_app
from llmroute.state import parse_vllm_metrics


def client():
    return TestClient(create_app("mock", "greedy"))


def ask(c, text, model="auto"):
    return c.post("/v1/chat/completions", json={"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": 64})


def test_gateway_routes_and_reports():
    with client() as c:
        r = ask(c, "What is the capital of France?")
        assert r.status_code == 200
        x = r.json()["x_routing"]
        assert x["model"] in {"edge-small", "edge-medium", "cloud-mid", "cloud-strong"}
        assert x["sensitivity"] == 0


def test_gateway_keeps_level2_local_and_blocks_explicit_cloud():
    with client() as c:
        text = "My Aadhaar is 2345 6789 0123, what documents do I need?"
        r = ask(c, text)
        assert r.json()["x_routing"]["tier"] == "edge"
        assert ask(c, text, model="cloud-strong").status_code == 403


def test_gateway_sanitizes_level1_for_cloud_and_restores():
    with client() as c:
        r = ask(c, "Email ravi@example.com a summary of quantum entropy.", model="cloud-mid")
        body = r.json()
        assert body["x_routing"]["mode"] == "sanitized"
        assert "ravi@example.com" in body["choices"][0]["message"]["content"]  # restored locally


def test_cloud_without_key_is_disabled_not_fatal(monkeypatch):
    for k in ["CLOUD_MID_KEY", "CLOUD_STRONG_KEY"]:
        monkeypatch.delenv(k, raising=False)
    with TestClient(create_app("kaggle", "greedy")) as c:
        assert c.get("/health").json()["disabled"] == ["cloud-mid", "cloud-strong"]
        assert ask(c, "hi", model="cloud-mid").status_code == 503


def test_parse_vllm_metrics_both_names():
    text = '# HELP x\nvllm:num_requests_running{model_name="m"} 3.0\nvllm:num_requests_waiting{model_name="m"} 2.0\nvllm:gpu_cache_usage_perc{model_name="m"} 0.4\n'
    assert parse_vllm_metrics(text) == {"running": 3.0, "waiting": 2.0, "kv_usage": 0.4}
    assert parse_vllm_metrics("vllm:kv_cache_usage_perc 0.7")["kv_usage"] == 0.7


def test_routerbench_builder_on_fake_frame():
    df = pd.DataFrame(
        {
            "sample_id": ["a", "b", "c"],
            "prompt": ["p1", "p2", "p3"],
            "eval_name": ["mmlu", "gsm8k", "mmlu"],
            "small": [1.0, 0.0, 1.0],
            "small|model_response": ["yes", "no answer here", "ok"],
            "small|total_cost": [1e-5, 2e-5, 1e-5],
            "big": [1.0, 1.0, 1.0],
            "big|model_response": ["y", "n", "o"],
            "big|total_cost": [1e-3, 1e-3, 1e-3],
        }
    )
    assert detect_models(df) == ["small", "big"]
    out = build_outcomes(df, {"edge-small": "small", "cloud-strong": "big"}, pii_frac=0.0)
    assert list(out["q::edge-small"]) == [1.0, 0.0, 1.0]
    assert {"len::cloud-strong", "rb_cost::edge-small", "split"} <= set(out.columns)
    try:
        build_outcomes(df, {"x": "missing"})
        raise AssertionError("expected KeyError")
    except KeyError as e:
        assert "Available" in str(e)
