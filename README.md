# DFlash phase timing on vllm-metal

Per-phase wall time of one engine step in [vllm-metal](https://github.com/vllm-project/vllm-metal)'s MLX backend, with and without DFlash speculative decoding. It answers one question: when DFlash is slower than no speculation, where does the step time go?

## Method

`phase_timing.py` runs an in-process `vllm.LLM` and wraps three boundaries the Metal model runner already has. It adds no GPU syncs.

| Phase | Boundary | What it holds |
|---|---|---|
| execute | `MetalModelRunner.execute_model` | builds and submits the target forward |
| target | `_sample_tokens` minus propose | waits for logits, samples, accepts |
| propose | `BlockDraftProposer.propose` | writes features to the draft KV, runs the draft block |
| other | rest of the step | scheduler and engine time |

`mx.async_eval` blocks for most of the target forward on this setup, so execute and target are not a clean split. The tables report their sum as **verify**.

Steps are grouped at each `execute_model` call. Only decode steps are kept, the first 8 of each `generate` call are dropped, and each number is a median over the remaining steps. Throughput is total emitted tokens over total wall time of the kept steps.

Settings: 128 output tokens, greedy, `ignore_eos`, prefix caching off, `max_model_len=4096`, `max_num_seqs=4`, 8 batches per batch size. Prompts are a 198-line sample of [RedHatAI/speculator_benchmarks](https://huggingface.co/datasets/RedHatAI/speculator_benchmarks) (Apache-2.0) built with vllm-metal's `tools/build_spec_bench_dataset.py`.

## Environment

- Apple M5 Pro, 24 GB, macOS 26.6.2
- vllm-metal `576f9b2` (main, 2026-12-05), native kernels built from source
- vLLM 0.34.0, MLX 0.32.4, mlx-lm 0.32.3.dev12
- Three rounds per arm, one engine per process

## Results

Throughput is the median of three rounds with the range in brackets. Verify and draft are batch 1 medians in ms.

### Qwen3-8B-4bit

| Arm | Batch 1 tok/s | Verify | Draft | Tokens/step | Batch 4 tok/s |
|---|---|---|---|---|---|
| no speculation | 60.3 (60.0-60.5) | 16.4 | 0.0 | 1.00 | 175.5 (175.3-190.1) |
| RedHat K=1 | 65.3 (65.1-65.8) | 18.1 | 9.4 | 1.81 | 134.3 (132.8-137.6) |
| RedHat K=2 | 81.8 (81.0-81.8) | 19.6 | 9.6 | 2.41 | 122.1 (121.9-123.4) |
| RedHat K=3 | 88.9 (87.3-90.3) | 21.2 | 9.7 | 2.79 | 137.0 (135.6-138.6) |
| RedHat K=5 | 73.8 (73.2-77.8) | 32.5 | 10.2 | 3.15 | 132.2 (131.3-133.0) |
| RedHat K=7 | 65.8 (65.1-69.3) | 38.8 | 11.5 | 3.32 | 130.4 (130.0-131.5) |
| RedHat K=3, schedule `[[1,1,3],[2,4,0]]` | 87.5 (87.3-90.4) | 22.1 | 9.7 | 2.79 | 158.9 (157.7-159.7) |
| z-lab K=1 | 58.4 (58.0-58.4) | 18.0 | 9.2 | 1.60 | 117.6 (116.4-118.7) |
| z-lab K=2 | 68.1 (64.9-68.2) | 19.4 | 9.5 | 1.98 | 103.8 (103.5-105.7) |
| z-lab K=3 | 71.5 (71.0-72.6) | 21.9 | 9.6 | 2.26 | 113.6 (113.5-115.3) |
| z-lab K=5 | 60.3 (57.6-61.3) | 30.2 | 9.8 | 2.46 | 109.5 (107.1-110.0) |
| z-lab K=7 | 54.0 (52.0-55.6) | 36.3 | 11.0 | 2.62 | 109.6 (108.3-110.1) |

Drafts: `RedHatAI/Qwen3-8B-speculator.dflash`, `z-lab/Qwen3-8B-DFlash-b16`.

### Qwen3-4B-4bit

| Arm | Batch 1 tok/s | Verify | Draft | Tokens/step | Batch 4 tok/s |
|---|---|---|---|---|---|
| no speculation | 103.3 (102.0-103.4) | 9.5 | 0.0 | 1.00 | 286.2 (280.9-291.6) |
| z-lab K=1 | 88.4 (50.8-91.3) | 11.5 | 5.5 | 1.52 | 205.5 (95.4-206.2) |
| z-lab K=2 | 104.5 (48.9-104.6) | 12.1 | 5.3 | 1.85 | 180.0 (112.9-187.3) |
| z-lab K=3 | 106.8 (106.6-106.9) | 13.2 | 5.4 | 2.02 | 182.9 (181.2-184.6) |
| z-lab K=5 | 90.6 (89.5-90.9) | 18.6 | 5.7 | 2.22 | 169.8 (167.3-170.1) |
| z-lab K=7 | 82.1 (81.1-82.9) | 21.9 | 6.5 | 2.34 | 179.5 (176.7-180.6) |
| z-lab K=3, schedule `[[1,1,3],[2,4,0]]` | 100.9 (97.9-106.0) | 13.3 | 5.6 | 2.02 | 249.0 (240.8-267.7) |

Draft: `z-lab/Qwen3-4B-DFlash-b16`.

### Verify cost by row count

Qwen3-8B, RedHat draft, batch 1. A step with draft width K sends K+1 rows through the target. K=4 and K=6 are single runs; the rest are medians of three.

| Rows | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Verify ms | 16.4 | 18.1 | 19.6 | 21.2 | 23.7 | 32.5 | 36.3 | 38.8 |

The cost steps up between 5 and 6 rows. The cause is not identified. A stack of MLX 4-bit quantized matmuls timed alone grows smoothly across the same row counts, so it is not that kernel by itself.

## Limits

- One machine and two target sizes. Most arms repeat within 3%.
- The machine has a slow state that halves throughput. A first sweep on 2026-12-05/06 ran entirely in it (no speculation at 36.6 tok/s against 60.3 here) and was discarded; a fixed MLX matmul probe took 112 ms then and 57 ms for these runs. Two Qwen3-4B runs in this sweep (z-lab K=1 and K=2, round 3) also hit it, which is the low end of their ranges. The cause is not identified. Each result file now records a `host` block; runs made after this sweep also record the probe time there.
- In-process harness, not HTTP serving, so absolute speeds differ from `vllm bench serve`.
- The two batch sizes use different prompt sets, so tokens per step is not comparable across them.
- Requests finish at different steps under speculation; batch 4 averages 3.0 to 3.8 active requests per step.
- Why `mx.async_eval` blocks is not traced.

## Reproduce

Clone next to a vllm-metal checkout with its virtualenv at `.venv-vllm-metal`, or set `VLLM_METAL_DIR`. Download the target and draft checkpoints into the Hugging Face cache first.

```bash
./sweep_main.sh            # Qwen3-8B, both drafts, K = 1 2 3 5 7
./sweep_4b.sh              # Qwen3-4B, z-lab draft
python summarize.py              # 8B table
python summarize.py -4b-v2-r     # 4B table
```

One arm by hand, from the vllm-metal directory:

```bash
.venv-vllm-metal/bin/python ../dflash-metal-phase-timing/phase_timing.py none
.venv-vllm-metal/bin/python ../dflash-metal-phase-timing/phase_timing.py redhat 3
FINE=1 .venv-vllm-metal/bin/python ../dflash-metal-phase-timing/phase_timing.py redhat 3
```

`FINE=1` adds one sync after the draft KV write to split the draft phase into ingest and forward. Those runs are kept separate (`*-fine-*`). On the RedHat Qwen3-8B draft at batch 1, ingest is 1.1 ms at every K and the draft forward is 8.5 ms at K=1, 8.8 ms at K=3 and 10.2 ms at K=7.

Scripts are Apache-2.0.
