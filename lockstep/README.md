# Fixed output length and closed-loop lockstep

Does a fixed output length (`--ignore-eos`, one length for every request) bias target-only vs speculative decoding comparisons under closed-loop load?

- `ttft_sync_probe.py <fixed|varied> <concurrency> [n]`: closed-loop aiohttp client against a server on :8000 (model name `bench`). Same spec_bench prompts; output length is 128 (fixed) or uniform 64-192 (varied). Prints median TTFT, tok/s and the share of arrivals within 20 ms of the previous one.
- `sync_matrix.sh`: runs both modes at concurrency 1, 2, 4, 8 for target-only and DFlash K=3, two rounds, for Qwen3-8B-4bit + RedHatAI/Qwen3-8B-speculator.dflash and Qwen3-4B-4bit + z-lab/Qwen3-4B-DFlash-b16. Needs `VLLM_METAL_DIR`.
- `results/results.jsonl`: raw results (vllm-metal 8165732, MLX 0.32.5, M5 Pro). `python summarize.py` prints the tables.
- `bench_serve_check.sh`: the same comparison with `vllm bench serve` instead of the custom client. Target-only Qwen3-8B-4bit, random dataset, 256 input tokens, concurrency 4 and 8, `--random-range-ratio 0` (fixed 128) vs `'{"input": 0, "output": 0.5}'` (64-192, input unchanged), two rounds. Results in `results/bench-serve/` (same build). Median TTFT, mean of two rounds: c=4 570 ms fixed vs 212 ms varied, c=8 1229 ms vs 209 ms.
