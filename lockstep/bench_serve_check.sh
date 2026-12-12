#!/bin/zsh
# vllm bench serve, target-only, fixed vs output-only varied length, c=4 and 8, 2 rounds (ABBA).
set -u
W=${VLLM_METAL_DIR:?}; O=$(cd "$(dirname "$0")" && pwd)/results/bench-serve; mkdir -p $O
BIN=$W/.venv-vllm-metal/bin; cd $W
export PYTORCH_ENABLE_MPS_FALLBACK=0 VLLM_ENABLE_V1_MULTIPROCESSING=1 HF_HUB_OFFLINE=1
$BIN/vllm serve mlx-community/Qwen3-8B-4bit --host 127.0.0.1 --port 8000 --served-model-name bench \
  --max-model-len 4096 --max-num-seqs 8 --max-num-batched-tokens 2048 \
  --no-enable-prefix-caching --generation-config vllm > $O/server.log 2>&1 &
SRV=$!; ok=0
for i in {1..300}; do curl -sf http://127.0.0.1:8000/health >/dev/null && { ok=1; break; }; sleep 2; done
(( ok )) || { echo "server failed"; kill $SRV; exit 1; }
bench() { # name ratio concurrency
  $BIN/vllm bench serve --model mlx-community/Qwen3-8B-4bit --served-model-name bench \
    --backend openai --base-url http://127.0.0.1:8000 --endpoint /v1/completions \
    --dataset-name random --random-input-len 256 --random-output-len 128 \
    --random-range-ratio "$2" --num-prompts $((12*$3)) --num-warmups $((2*$3)) \
    --request-rate inf --max-concurrency $3 --ignore-eos --temperature 0 --seed 713 \
    --percentile-metrics ttft,tpot,e2el --metric-percentiles 50,95,99 \
    --save-result --save-detailed --result-dir $O --result-filename $1.json > $O/$1.log 2>&1
  echo "$1 rc=$?"
}
for c in 4 8; do
  bench fixed-c$c-r1 0 $c
  bench varied-c$c-r1 '{"input": 0, "output": 0.5}' $c
  bench varied-c$c-r2 '{"input": 0, "output": 0.5}' $c
  bench fixed-c$c-r2 0 $c
done
kill $SRV; wait $SRV 2>/dev/null
echo DONE $(git -C $W rev-parse --short HEAD)
