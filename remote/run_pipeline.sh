#!/usr/bin/env bash
# Full remote pipeline (Kaggle / Colab / DGX). Each step skips itself if its output exists,
# so it is safe to re-run after a session dies. Assumes the model servers are already up
# (remote/serve_vllm.sh or remote/dgx/serve_containers.sh).
#
#   PROFILE=kaggle bash remote/run_pipeline.sh            # everything
#   PROFILE=kaggle STEPS="data predict sim" bash remote/run_pipeline.sh
set -euo pipefail
PROFILE=${PROFILE:-kaggle}
STEPS=${STEPS:-"data predict profile sim"}
HW=$(python -c "from llmroute.config import load_profile as l; print(l('$PROFILE').hardware)")
A=artifacts; mkdir -p $A results logs
has() { [[ " $STEPS " == *" $1 "* ]]; }

if has data; then
  [ -f $A/outcomes.csv.gz ] || python -m llmroute.data.routerbench --profile "$PROFILE" --out $A/outcomes.csv.gz
  [ -f $A/burstgpt_timestamps.csv.gz ] || python -m llmroute.data.burstgpt --out $A/burstgpt_timestamps.csv.gz
fi

if has predict; then
  [ -f $A/knn_index.npz ] || python -m llmroute.predictors.build --outcomes $A/outcomes.csv.gz --index $A/knn_index.npz
fi

if has profile; then
  LAT=$A/latency_${HW}.json
  if [ ! -f "$LAT" ]; then
    eval "$(python - <<EOF
from llmroute.config import load_profile
for m in load_profile('$PROFILE').models:
    if m.tier == 'edge':
        print(f'python -m llmroute.profiling.profile --url {m.base_url} --model {m.served_model} --name {m.name} --out $A/profile_{m.name}.csv;')
EOF
)"
    # cross-instance slow-down when edge models share a GPU (Colab, DGX)
    if [ "$PROFILE" != "kaggle" ]; then
      python - <<EOF > logs/bg_cmd.sh
from llmroute.config import load_profile
e = [m for m in load_profile('$PROFILE').models if m.tier == 'edge']
a, b = e[0], e[1]
print(f'python -m llmroute.profiling.profile --url {a.base_url} --model {a.served_model} --name {a.name} --background-url {b.base_url} --background-model {b.served_model} --background-concurrency 8,16 --concurrency 1,4,16 --out $A/profile_{a.name}_bg.csv')
EOF
      bash logs/bg_cmd.sh
    fi
    python -m llmroute.profiling.fit --hardware "$HW" --csv $A/profile_*.csv --out "$LAT"
  fi
fi

if has sim; then
  python -m llmroute.sim.run --profile "$PROFILE" --outcomes $A/outcomes.csv.gz \
    --burstgpt $A/burstgpt_timestamps.csv.gz --arrival both --rates 1,2,4,8 \
    --policies greedy,quality-only,jsq,threshold-0.1,fused,always-edge,always-cloud,random,oracle-quality \
    --privacy-modes hard,soft,off --seeds 0,1,2 --long-frac ${LONG_FRAC:-0.5} --out results/e3_e4
  # E2: cost-quality on the table as it is (no load), the RouterBench-comparable setting
  python -m llmroute.sim.run --profile "$PROFILE" --outcomes $A/outcomes.csv.gz --arrival poisson --rates 0.2 \
    --policies greedy,quality-only,threshold-0.05,threshold-0.1,threshold-0.2,always-edge,always-cloud,random,oracle-quality \
    --seeds 0 --n 3000 --out results/e2
fi
echo "done. Copy artifacts/ and results/ back (small files) — see remote/README.md"
