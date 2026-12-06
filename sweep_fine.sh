#!/bin/zsh
# FINE=1 split of the draft phase (ingest vs draft forward), Qwen3-8B RedHat draft.
W=${VLLM_METAL_DIR:-$(cd "$(dirname "$0")/../vllm-metal" && pwd)}
B=$(cd "$(dirname "$0")" && pwd)
cd $W; export HF_HUB_OFFLINE=1 FINE=1
for r in 1 2 3; do
  export RUN=-main-r$r
  for k in 1 3 7; do
    [[ -f $B/results/phase-redhat-k$k-fine$RUN.json ]] && continue
    echo "== redhat k$k r$r"
    .venv-vllm-metal/bin/python $B/phase_timing.py redhat $k 2>&1 | grep -E '^\{"batch_size"|Error|Traceback'
  done
done
echo DONE $(git -C $W rev-parse --short HEAD)
