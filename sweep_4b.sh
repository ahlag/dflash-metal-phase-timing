#!/bin/zsh
# Qwen3-4B: three rounds of no speculation, z-lab K sweep and one scheduled arm.
W=${VLLM_METAL_DIR:-$(cd "$(dirname "$0")/../vllm-metal" && pwd)}
B=$(cd "$(dirname "$0")" && pwd)
cd $W; export HF_HUB_OFFLINE=1 SIZE=4B
run() { [[ -f $B/results/$1.json ]] && return; echo "== $1"; "${@:2}" 2>&1 | grep -E '^\{"batch_size"|Error|Traceback'; }
for r in 1 2 3; do
  export RUN=-4b-${TAG:-main}-r$r
  run phase-none$RUN .venv-vllm-metal/bin/python $B/phase_timing.py none
  for k in 1 2 3 5 7; do
    run phase-zlab-k$k$RUN .venv-vllm-metal/bin/python $B/phase_timing.py zlab $k
  done
  SCHEDULE='[[1,1,3],[2,4,0]]' run phase-zlab-k3-sched$RUN .venv-vllm-metal/bin/python $B/phase_timing.py zlab 3
done
echo DONE $(git -C $W rev-parse --short HEAD)
