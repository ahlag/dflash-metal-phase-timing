# DFlash phase timing on vllm-metal

Per-phase wall time of one engine step in [vllm-metal](https://github.com/vllm-project/vllm-metal)'s MLX backend, with and without DFlash speculative decoding. It answers one question: when DFlash is slower than no speculation, where does the step time go?

> [!WARNING]
> The result tables below are under review. A control run on 2026-12-06 on the same machine and commit measured every arm 1.6 to 2 times faster (no speculation: 59.5 tok/s at batch 1, against 36.6 in the table), with a different ranking of arms. The earlier runs were probably slowed by other load on the machine. Do not rely on these numbers until they are re-measured.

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
| no speculation | 36.6 (36.1-38.8) | 27.0 | 0 | 1.00 | 86.4 (83.0-87.3) |
| RedHat K=1 | 34.6 (34.2-35.3) | 38.5 | 12.3 | 1.81 | 69.8 (65.7-72.4) |
| RedHat K=2 | 41.6 (40.1-44.3) | 45.1 | 11.7 | 2.41 | 63.5 (60.5-70.6) |
| RedHat K=3 | 41.4 (39.7-46.1) | 51.8 | 13.3 | 2.79 | 70.2 (69.6-79.9) |
| RedHat K=5 | 36.8 (35.4-38.3) | 67.5 | 14.7 | 3.15 | 70.8 (68.4-76.4) |
| RedHat K=7 | 33.7 (31.0-36.8) | 77.1 | 17.6 | 3.32 | 70.0 (68.1-77.9) |
| RedHat K=3, schedule `[[1,1,3],[2,4,0]]` | 44.9 (39.8-46.3) | 48.0 | 12.4 | 2.79 | 86.5 (77.3-86.8) |
| z-lab K=1 | 30.3 (29.9-33.7) | 37.4 | 12.4 | 1.60 | 62.4 (58.6-65.6) |
| z-lab K=2 | 34.0 (34.0-36.1) | 45.1 | 11.8 | 1.98 | 54.6 (52.7-54.9) |
| z-lab K=3 | 35.5 (33.9-37.4) | 48.7 | 12.3 | 2.26 | 64.2 (61.0-65.7) |
| z-lab K=5 | 30.5 (26.8-31.6) | 66.9 | 13.6 | 2.46 | 61.3 (61.2-62.2) |
| z-lab K=7 | 29.1 (27.7-29.3) | 73.5 | 16.1 | 2.62 | 64.7 (60.6-65.4) |

Drafts: `RedHatAI/Qwen3-8B-speculator.dflash`, `z-lab/Qwen3-8B-DFlash-b16`.

### Qwen3-4B-4bit

| Arm | Batch 1 tok/s | Verify | Draft | Tokens/step | Batch 4 tok/s |
|---|---|---|---|---|---|
| no speculation | 61.2 (49.7-65.1) | 15.8 | 0 | 1.00 | 150.0 (136.3-158.1) |
| z-lab K=1 | 52.3 (49.9-53.1) | 21.9 | 6.9 | 1.52 | 107.7 (107.6-112.1) |
| z-lab K=2 | 55.8 (51.5-57.1) | 25.7 | 7.2 | 1.85 | 99.7 (99.1-101.5) |
| z-lab K=3 | 52.1 (49.0-53.3) | 29.8 | 7.8 | 2.02 | 99.7 (98.0-102.3) |
| z-lab K=5 | 45.8 (43.9-46.7) | 39.4 | 8.6 | 2.22 | 95.7 (93.1-96.0) |
| z-lab K=7 | 43.5 (43.3-43.8) | 43.1 | 10.0 | 2.34 | 97.6 (90.4-98.2) |
| z-lab K=3, schedule `[[1,1,3],[2,4,0]]` | 54.2 (49.8-54.7) | 28.5 | 7.7 | 2.02 | 136.6 (129.2-136.6) |

Draft: `z-lab/Qwen3-4B-DFlash-b16`.

## Limits

- One machine and two target sizes. Run-to-run spread reaches about 8% on some arms.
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
python summarize.py -4b-main-r   # 4B table
```

One arm by hand, from the vllm-metal directory:

```bash
.venv-vllm-metal/bin/python ../dflash-metal-phase-timing/phase_timing.py none
.venv-vllm-metal/bin/python ../dflash-metal-phase-timing/phase_timing.py redhat 3
FINE=1 .venv-vllm-metal/bin/python ../dflash-metal-phase-timing/phase_timing.py redhat 3
```

`FINE=1` adds one sync after the draft KV write to split the draft phase into ingest and forward. It changes the timing, so those runs are kept separate (`*-fine-*`).

Scripts are Apache-2.0.
