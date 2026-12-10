# Fixed output length and closed-loop lockstep

Does a fixed output length (`--ignore-eos`, one length for every request) bias target-only vs speculative decoding comparisons under closed-loop load?

- `ttft_sync_probe.py <fixed|varied> <concurrency> [n]`: closed-loop aiohttp client against a server on :8000 (model name `bench`). Same spec_bench prompts; output length is 128 (fixed) or uniform 64-192 (varied). Prints median TTFT, tok/s and the share of arrivals within 20 ms of the previous one.
- `sync_matrix.sh`: runs both modes at concurrency 1, 2, 4, 8 for target-only and DFlash K=3, two rounds, for Qwen3-8B-4bit + RedHatAI/Qwen3-8B-speculator.dflash and Qwen3-4B-4bit + z-lab/Qwen3-4B-DFlash-b16. Needs `VLLM_METAL_DIR`.
- `results/results.jsonl`: raw results (vllm-metal 8165732, MLX 0.32.5, M5 Pro). `python summarize.py` prints the tables.
