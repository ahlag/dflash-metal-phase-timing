#!/bin/zsh
# Three rounds of every arm on the checked-out vllm-metal, one engine at a time.
W=${VLLM_METAL_DIR:-$(cd "$(dirname "$0")/../vllm-metal" && pwd)}
B=$(cd "$(dirname "$0")" && pwd)
cd $W; export HF_HUB_OFFLINE=1
run() { [[ -f $B/results/$1.json ]] && return; echo "== $1"; "${@:2}" 2>&1 | grep -E '^\{"batch_size"|Error|Traceback'; }
for r in 1 2 3; do
  export RUN=-${TAG:-main}-r$r
  run phase-none$RUN .venv-vllm-metal/bin/python $B/phase_timing.py none
  for d in redhat zlab; do for k in 1 2 3 5 7; do
    run phase-$d-k$k$RUN .venv-vllm-metal/bin/python $B/phase_timing.py $d $k
  done; done
  SCHEDULE='[[1,1,3],[2,4,0]]' run phase-redhat-k3-sched$RUN .venv-vllm-metal/bin/python $B/phase_timing.py redhat 3
done
echo DONE $(git -C $W rev-parse --short HEAD)
