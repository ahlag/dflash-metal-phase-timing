#!/bin/zsh
# Fixed vs varied output length, target-only vs DFlash K=3, two target/draft pairs, c = 1 2 4 8.
set -u
W=${VLLM_METAL_DIR:?}; B=$(cd "$(dirname "$0")" && pwd); O=$B/results; mkdir -p $O
BIN=$W/.venv-vllm-metal/bin; HUB=~/.cache/huggingface/hub
snap() { ls -d $HUB/models--$1/snapshots/*/ | head -1; }
cd $W
export PYTORCH_ENABLE_MPS_FALLBACK=0 VLLM_ENABLE_V1_MULTIPROCESSING=1 HF_HUB_OFFLINE=1
for pair in 8b 4b; do
  case $pair in
    8b) TGT=mlx-community/Qwen3-8B-4bit; DRAFT=$(snap RedHatAI--Qwen3-8B-speculator.dflash) ;;
    4b) TGT=mlx-community/Qwen3-4B-4bit; DRAFT=$(snap z-lab--Qwen3-4B-DFlash-b16) ;;
  esac
  for run in none:1 k3:1 k3:2 none:2; do
    arm=${run%:*}; r=${run#*:}; spec=()
    [[ $arm == k3 ]] && spec=(--speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":3}")
    $BIN/vllm serve $TGT --host 127.0.0.1 --port 8000 --served-model-name bench \
      --max-model-len 4096 --max-num-seqs 8 --max-num-batched-tokens 2048 \
      --no-enable-prefix-caching --generation-config vllm "${spec[@]}" > $O/server-$pair-$arm-r$r.log 2>&1 &
    S=$!; ok=0
    for i in {1..300}; do curl -sf http://127.0.0.1:8000/health >/dev/null && { ok=1; break; }; sleep 2; done
    (( ok )) || { echo "server $pair $arm r$r failed"; kill $S; exit 1; }
    $BIN/python $B/ttft_sync_probe.py fixed 8 24 > /dev/null   # warm up batch shapes
    for c in 1 2 4 8; do for m in fixed varied; do
      echo "{\"pair\":\"$pair\",\"arm\":\"$arm\",\"round\":$r,\"res\":$($BIN/python $B/ttft_sync_probe.py $m $c)}" | tee -a $O/results.jsonl
    done; done
    kill $S; wait $S 2>/dev/null; sleep 5
  done
done
echo DONE $(git -C $W rev-parse --short HEAD)
