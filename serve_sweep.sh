#!/bin/zsh
# HTTP serving with vllm bench serve: none, z-lab and RedHat at K=3 and K=7, two rounds.
set -u
W=${VLLM_METAL_DIR:-$(cd "$(dirname "$0")/../vllm-metal" && pwd)}
B=$(cd "$(dirname "$0")" && pwd)
O=${OUT:-$B/results/serve}; mkdir -p $O
BIN=$W/.venv-vllm-metal/bin
HUB=~/.cache/huggingface/hub
ZLAB=$(ls -d $HUB/models--z-lab--Qwen3-8B-DFlash-b16/snapshots/*/ | head -1)
REDHAT=$(ls -d $HUB/models--RedHatAI--Qwen3-8B-speculator.dflash/snapshots/*/ | head -1)
cd $W
export PYTORCH_ENABLE_MPS_FALLBACK=0 VLLM_ENABLE_V1_MULTIPROCESSING=1 HF_HUB_OFFLINE=1

probe() { $BIN/python -c "
import time, mlx.core as mx
big = mx.random.normal((4096, 4096)); ts = []
for _ in range(4):
    y = big
    for _ in range(8): y = (y @ big) * 1e-3
    t = time.perf_counter(); mx.eval(y); ts.append(1e3 * (time.perf_counter() - t))
print(f'probe_ms {min(ts[1:]):.0f}')"; }

serve() {  # $1 = arm (none | zlab-K | redhat-K), $2 = round
  local spec=() draft=${1%-*} k=${1#*-}
  case $draft in
    zlab)   spec=(--speculative-config "{\"method\":\"dflash\",\"model\":\"$ZLAB\",\"num_speculative_tokens\":$k}") ;;
    redhat) spec=(--speculative-config "{\"method\":\"dflash\",\"model\":\"$REDHAT\",\"num_speculative_tokens\":$k}") ;;
  esac
  $BIN/vllm serve mlx-community/Qwen3-8B-4bit --host 127.0.0.1 --port 8000 --served-model-name bench \
    --max-model-len 4096 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --generation-config vllm "${spec[@]}" > $O/server-$1-r$2.log 2>&1 &
  SERVER=$!
  for i in {1..300}; do curl -sf http://127.0.0.1:8000/health >/dev/null && return 0; sleep 2; done
  echo "server $1 failed to start"; kill $SERVER; return 1
}

bench() {  # $1 = arm, $2 = round, $3 = concurrency
  $BIN/vllm bench serve --model mlx-community/Qwen3-8B-4bit --served-model-name bench \
    --backend openai --base-url http://127.0.0.1:8000 --endpoint /v1/completions \
    --dataset-name spec_bench --dataset-path $B/spec_bench_sample.jsonl --spec-bench-output-len 128 \
    --num-prompts $(( $3 == 1 ? 24 : 48 )) --num-warmups 2 --request-rate inf --max-concurrency $3 \
    --ignore-eos --temperature 0 --top-p 1.0 --top-k -1 --seed 0 \
    --percentile-metrics ttft,tpot,e2el --metric-percentiles 50,95 \
    --save-result --result-dir $O --result-filename $1-r$2-c$3.json > $O/bench-$1-r$2-c$3.log 2>&1
  grep -E "Output token throughput" $O/bench-$1-r$2-c$3.log | sed "s/^/$1 r$2 c$3 /"
}

for run in none:1 zlab-3:1 redhat-3:1 zlab-7:1 redhat-7:1 redhat-7:2 zlab-7:2 redhat-3:2 zlab-3:2 none:2; do
  arm=${run%:*}; round=${run#*:}
  [[ -f $O/$arm-r$round-c4.json ]] && { echo "skip $arm r$round"; continue; }
  echo "$arm r$round $(probe)"
  serve $arm $round || exit 1
  bench $arm $round 1; bench $arm $round 4
  kill $SERVER; wait $SERVER 2>/dev/null; sleep 5
done
echo DONE $(git -C $W rev-parse --short HEAD)
