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

The cost steps up between 5 and 6 rows. The next section shows the same step without speculation and traces it to MLX's 4-bit quantized matmul.

### Row cost without speculation

One-token decode steps on Qwen3-8B-4bit with no drafter, one row per request, mean of two rounds. `BATCH_SIZES=1,...,12 phase_timing.py none` for vllm-metal, `row_cost_mlx.py` for plain `mlx_lm` with a 200-token context.

| Rows | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vllm-metal, ms | 17.0 | 18.5 | 20.1 | 23.0 | 26.9 | 34.0 | 40.5 | 40.8 | 46.9 | 47.9 | 59.6 | 60.3 |
| vllm-metal, `VLLM_METAL_DISABLE_GQA_DECODE=1`, ms | 16.5 | 17.3 | 19.0 | 21.5 | 25.8 | 31.9 | 38.2 | 38.7 | 45.5 | 46.5 | 58.0 | 58.5 |
| plain `mlx_lm`, ms | 17.0 | 17.7 | 19.3 | 21.1 | 23.8 | 30.8 | 36.7 | 37.0 | 42.8 | 43.4 | 54.2 | 54.5 |
| vllm-metal, tok/s | 58 | 108 | 149 | 175 | 188 | 177 | 174 | 196 | 192 | 208 | 183 | 199 |

The step between 5 and 6 rows needs no speculation, and plain `mlx_lm` shows the same curve, so the cost is below vllm-metal. Throughput stops growing at about 4 rows. Whether the default run took the GQA decode route was not confirmed.

`row_split_mlx.py` splits the plain `mlx_lm` step. "Blocks without attention" runs the norms, the four attention projections and the MLP of all 36 blocks on a random `bfloat16` input, which is the 4-bit quantized linears. The remainder is attention over the context and the embedding lookup.

| Rows | Full step | Blocks without attention | Output head | Remainder |
|---|---|---|---|---|
| 1 | 16.9 | 14.7 | 1.4 | 0.8 |
| 4 | 23.5 | 19.3 | 1.6 | 2.5 |
| 5 | 26.0 | 21.6 | 1.8 | 2.6 |
| 6 | 33.5 | 28.2 | 2.5 | 2.8 |
| 8 | 39.2 | 33.4 | 3.0 | 2.8 |
| 12 | 56.5 | 48.3 | 4.7 | 3.5 |

From 1 to 12 rows the step grows by 39.6 ms: 33.6 ms in the quantized linears, 3.3 ms in the output head, 2.7 ms in the rest.

`dense_probe.py` times a synthetic stack with the same layer shapes (36 x four 4096x4096, two 4096 to 12288, one 12288 to 4096), once with 4-bit weights and once with dense `bfloat16` weights. MLX 0.32.4, ms per pass:

| Rows | 1 | 4 | 6 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|
| 4-bit quantized | 16.8 | 22.8 | 33.3 | 41.8 | 62.8 | 60.1 | 76.2 | 63.9 |
| dense `bfloat16` | 55.7 | 56.1 | 55.4 | 55.6 | 58.8 | 57.6 | 58.2 | 59.1 |

The dense stack is flat, so the per-row cost belongs to the quantized kernel and is not a compute limit of the GPU. The quantized cost is not monotonic in the row count.

`qmm_alternatives_probe.py` times each layer shape alone. MLX picks the kernel from the row count; for the 4096 to 12288 projection the switch sits at 13 rows (microseconds per call):

| Rows | 1 | 5 | 6 | 8 | 12 | 13 | 16 |
|---|---|---|---|---|---|---|---|
| 4096 to 12288 | 103 | 150 | 198 | 257 | 400 | 208 | 193 |
| 4096 to 4096 | 31 | 53 | 73 | 87 | 131 | 158 | 176 |
| 12288 to 4096 | 101 | 166 | 219 | 278 | 432 | 533 | 536 |

`pad_rows_probe.py` checks that reading in a real model: it pads only the MLP gate and up projections to 13 rows in plain `mlx_lm` and times decode steps. It is an experiment, not a proposed change.

| Rows | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|
| stock, ms | 31.0 | 36.8 | 37.3 | 44.0 | 45.6 | 57.3 | 57.6 |
| padded, ms | 30.8 | 37.1 | 37.1 | 40.2 | 42.1 | 48.1 | 48.3 |

Which kernel switch produces the step between 5 and 6 rows is not identified.

### Batch 2 and 3

RedHat draft, Qwen3-8B-4bit, tok/s, mean of two rounds (`BATCH_SIZES=2,3`).

| Arm | Batch 2 | Batch 3 |
|---|---|---|
| no speculation | 113.0 | 155.5 |
| K=1 | 105.9 | 119.1 |
| K=2 | 102.4 | 114.3 |
| K=3 | 101.4 | 106.1 |
| K=3, schedule `[[1,1,3],[2,4,0]]` (K=0 here) | 100.7 | 139.3 |

No width beats no speculation from batch 2. The draft costs about 10 ms per step at any batch size, while batching has already cut the cost per token without speculation from 16.5 ms to 8.8 ms.

### HTTP serving

`serve_sweep.sh`: `vllm serve` and `vllm bench serve` on the same commit, 128 output tokens, 24 prompts at concurrency 1 and 48 at concurrency 4, two rounds. Output tok/s, mean of the two rounds; round 2 ran 10 to 15% below round 1 in every arm.

| Arm | Concurrency 1 | vs none | Concurrency 4 | vs none |
|---|---|---|---|---|
| no speculation | 52.3 | | 128.7 | |
| RedHat K=3 | 60.8 | +16% | 100.8 | -22% |
| z-lab K=3 | 54.8 | +5% | 94.2 | -27% |
| RedHat K=7 | 45.5 | -13% | 98.8 | -23% |
| z-lab K=7 | 39.7 | -24% | 90.8 | -29% |

Serving counts whole requests, including time to first token; the in-process tables count steady decode steps only.

### MLX 0.32.5

Everything above is MLX 0.32.4, which vllm-metal `576f9b2` pins. The tables below repeat the runs on the same commit with only `mlx` and `mlx-metal` moved to 0.32.5 and the native kernels rebuilt from source (they compiled unchanged). 0.32.5 adds staged affine quantized matmul kernels ([mlx#4682](https://github.com/ml-explore/mlx/pull/4682)).

Target-only decode step, one row per request, mean of two rounds:

| Rows | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| vllm-metal, MLX 0.32.4, ms | 17.0 | 18.5 | 23.0 | 34.0 | 40.8 | 47.9 | 60.3 | | |
| vllm-metal, MLX 0.32.5, ms | 16.4 | 17.3 | 19.2 | 20.7 | 20.9 | 22.2 | 23.0 | 23.2 | 23.9 |
| plain `mlx_lm`, MLX 0.32.5, ms | 17.0 | 17.7 | 19.4 | 20.2 | 20.9 | 21.4 | 22.5 | | |
| vllm-metal, MLX 0.32.5, tok/s | 60 | 115 | 210 | 291 | 380 | 449 | 518 | 593 | 663 |

In-process harness, RedHat draft, tok/s. 0.32.4 is the median of three rounds from the first table, 0.32.5 the mean of two:

| Arm | Batch 1, 0.32.4 | Batch 1, 0.32.5 | Batch 4, 0.32.4 | Batch 4, 0.32.5 |
|---|---|---|---|---|
| no speculation | 60.3 | 58.7 | 175.5 | 203.5 |
| K=1 | 65.3 | 64.7 | 134.3 | 202.1 |
| K=2 | 81.8 | 82.2 | 122.1 | 243.9 |
| K=3 | 88.9 | 95.8 | 137.0 | 258.7 |
| K=5 | 73.8 | 109.8 | 132.2 | 221.0 |
| K=7 | 65.8 | 116.7 | 130.4 | 213.8 |
| K=3, schedule `[[1,1,3],[2,4,0]]` | 87.5 | 96.5 | 158.9 | 185.8 |

The no-speculation figure at batch 1 on 0.32.5 had one low round (56.8); the other round and both row sweeps gave 60.4 to 60.6. A 0.32.4 control run at the end of the session gave 60.5 and 188.8 tok/s.

HTTP serving with `serve_sweep.sh`, output tok/s, mean of two rounds, percentages against no speculation on the same MLX version:

| Arm | c=1, 0.32.4 | c=1, 0.32.5 | c=4, 0.32.4 | c=4, 0.32.5 |
|---|---|---|---|---|
| no speculation | 52.3 | 53.6 | 128.7 | 157.5 |
| RedHat K=3 | 60.8 (+16%) | 67.9 (+27%) | 100.8 (-22%) | 178.3 (+13%) |
| z-lab K=3 | 54.8 (+5%) | 62.3 (+16%) | 94.2 (-27%) | 174.5 (+11%) |
| RedHat K=7 | 45.5 (-13%) | 75.1 (+40%) | 98.8 (-23%) | 154.4 (-2%) |
| z-lab K=7 | 39.7 (-24%) | 67.2 (+25%) | 90.8 (-29%) | 146.5 (-7%) |

vllm-metal's `tools/check_parity` (Qwen3-8B-4bit, 32 tokens, batch sizes 1, 2 and 4, top-k 5):

| Run | EXACT | TOP_K_MATCH | FAIL |
|---|---|---|---|
| plain serving, MLX 0.32.4 | 84 | 36 | 0 |
| plain serving, MLX 0.32.5 | 79 | 41 | 0 |
| DFlash K=3, MLX 0.32.4 | 260 | 100 | 0 |
| DFlash K=3, MLX 0.32.5 | 250 | 110 | 0 |

The synthetic probes above (`dense_probe.py`, `qmm_alternatives_probe.py`, `pad_rows_probe.py`) build their weights with `mx.quantize`, which gives `float32` scales and biases. The checkpoint stores them as `bfloat16`. On 0.32.4 the two behave alike. On 0.32.5 the new kernels apply only to the `bfloat16` case, so those probes do not show the improvement; `scales_probe.py` shows the difference (16 rows: 36.7 ms with `float32` scales, 17.4 ms with `bfloat16`).

## Limits

- One machine and two target sizes. Most arms repeat within 3%.
- The machine has a slow state that halves throughput. A first sweep on 2026-12-05/06 ran entirely in it (no speculation at 36.6 tok/s against 60.3 here) and was discarded; a fixed MLX matmul probe took 112 ms then and 57 ms for these runs. Two Qwen3-4B runs in this sweep (z-lab K=1 and K=2, round 3) also hit it, which is the low end of their ranges. The cause is not identified. Each result file now records a `host` block; runs made after this sweep also record the probe time there.
- The phase tables come from the in-process harness, so absolute speeds differ from `vllm bench serve`; see HTTP serving above.
- All prompts are short (a few hundred tokens). Long contexts are not measured.
- The MLX 0.32.5 runs are one machine (M5 Pro), one model and two rounds; other chips are not measured. PyTorch MPS is not measured.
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
./serve_sweep.sh           # HTTP serving, results in results/serve (set OUT for another folder)
```

Row cost, from the vllm-metal directory:

```bash
BATCH_SIZES=1,2,3,4,5,6,7,8,9,10,11,12 RUN=-rows-r1 .venv-vllm-metal/bin/python ../dflash-metal-phase-timing/phase_timing.py none
.venv-vllm-metal/bin/python ../dflash-metal-phase-timing/row_cost_mlx.py
.venv-vllm-metal/bin/python ../dflash-metal-phase-timing/row_split_mlx.py
.venv-vllm-metal/bin/python ../dflash-metal-phase-timing/dense_probe.py
.venv-vllm-metal/bin/python ../dflash-metal-phase-timing/qmm_alternatives_probe.py
.venv-vllm-metal/bin/python ../dflash-metal-phase-timing/pad_rows_probe.py
```

One arm by hand, from the vllm-metal directory:

```bash
.venv-vllm-metal/bin/python ../dflash-metal-phase-timing/phase_timing.py none
.venv-vllm-metal/bin/python ../dflash-metal-phase-timing/phase_timing.py redhat 3
FINE=1 .venv-vllm-metal/bin/python ../dflash-metal-phase-timing/phase_timing.py redhat 3
```

`FINE=1` adds one sync after the draft KV write to split the draft phase into ingest and forward. Those runs are kept separate (`*-fine-*`). On the RedHat Qwen3-8B draft at batch 1, ingest is 1.1 ms at every K and the draft forward is 8.5 ms at K=1, 8.8 ms at K=3 and 10.2 ms at K=7.

Scripts are Apache-2.0.
