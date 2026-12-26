# Running on Kaggle, Colab and the DGX Spark

The laptop holds only code. Everything that downloads data or models runs here.

## Kaggle (2x T4) and Colab (1x T4)

Use [../notebooks/remote_quickstart.ipynb](../notebooks/remote_quickstart.ipynb). The same steps by hand:

```bash
git clone https://github.com/vivek-boini/LLM-Routing.git && cd LLM-Routing
pip install vllm && pip install -e ".[data,ml,rl]"

# edge models (Kaggle: one per GPU; Colab: both on GPU 0 with 0.42 memory each)
bash remote/serve_vllm.sh edge-small  Qwen/Qwen2.5-1.5B-Instruct 8001 0 0.85 4096 half
bash remote/serve_vllm.sh edge-medium Qwen/Qwen2.5-3B-Instruct   8002 1 0.85 4096 half

PROFILE=kaggle bash remote/run_pipeline.sh      # data -> predictors -> profiling -> experiments
```

| Step | Command | Output (small, safe to copy back) |
|---|---|---|
| RouterBench columns | `python -m llmroute.data.routerbench --inspect` | printed |
| Outcome table | `python -m llmroute.data.routerbench --profile kaggle` | `artifacts/outcomes.csv.gz` |
| Arrivals | `python -m llmroute.data.burstgpt` | `artifacts/burstgpt_timestamps.csv.gz` |
| kNN predictor (E1) | `python -m llmroute.predictors.build --outcomes artifacts/outcomes.csv.gz` | `artifacts/knn_index.npz`, `e1_knn_report.json` |
| DistilBERT (E1) | `python -m llmroute.predictors.train_bert --outcomes artifacts/outcomes.csv.gz` | `bert_q::` columns, `e1_bert_report.json` |
| Latency profiling | `python -m llmroute.profiling.profile ...` then `...profiling.fit` | `artifacts/latency_<hw>.json` |
| Experiments (E3, E4) | `python -m llmroute.sim.run ...` | `results/.../summary.csv` |
| DQN (G3) | `python -m llmroute.sim.train_dqn ...` | `artifacts/dqn_router.zip` |
| Live validation (E5) | gateway + `python -m llmroute.profiling.replay ...` | `results/e5/summary.json` |

**Before running the outcome table:** `--inspect` prints RouterBench's real model names. If
the `quality_source` names in the profile differ, the builder stops and lists the available
names. Edit the profile, then rerun.

**Sessions die.** Kaggle sessions end after 12 h, and Colab disconnects when idle.
`run_pipeline.sh` skips steps whose output already exists. Download `llmroute_outputs.tgz`
(last notebook cell) before a session ends.

**Secrets.** Put free-tier API keys in Kaggle Secrets / Colab `userdata` and export them as
`CLOUD_MID_KEY` / `CLOUD_STRONG_KEY`. Never write them into a notebook cell. Without a key,
that cloud model is disabled and routing continues without it.

**Laptop access to the remote models (optional).** `bash remote/tunnel.sh 8001` prints a
`https://….trycloudflare.com` URL. Put `<url>/v1` in the laptop `.env` as `EDGE_SMALL_URL`.
Anyone who has the URL can use the server, so stop the tunnel when you're done. Never
profile through a tunnel: the internet round trip would end up in the latency constants.

## DGX Spark (ARM64, 128 GB unified memory)

```bash
export VLLM_IMAGE=<vLLM image from NVIDIA's DGX Spark playbook / NGC>
bash remote/dgx/serve_containers.sh                 # edge-small, edge-medium (FP8)
CLOUD_STANDIN=1 bash remote/dgx/serve_containers.sh # + large local "cloud" for load tests
# The rest of the project is plain Python. Install it in a venv on the Spark:
pip install -e ".[data,ml,rl,privacy]"
PROFILE=dgx bash remote/run_pipeline.sh
```

Both edge models share one GPU on the Spark, so the pipeline also profiles them under
cross-instance load. The fit then learns `c1`, the slow-down of one model caused by the
other's batch.
