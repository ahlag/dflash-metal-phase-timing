"""One-token decode step time by batch size in plain mlx_lm (no vllm-metal).

Question: the vllm-metal target forward gets expensive per row above about
5 rows. Is that cost in vllm-metal's path, or below it in MLX / the hardware?
If plain mlx_lm shows the same curve, it is below vllm-metal.

Each batch size prefills the same CONTEXT-token prompt B times into a fresh
KV cache, then times greedy one-token steps. Median over STEPS after WARMUP.
"""

import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

MODEL = "mlx-community/Qwen3-8B-4bit"
CONTEXT, WARMUP, STEPS, ROUNDS = 200, 8, 40, 2
BATCH_SIZES = range(1, 13)


def gpu_probe_ms():
    """Same fixed workload as phase_timing.py; about 57 ms on a quiet M5 Pro."""
    big = mx.random.normal((4096, 4096))
    times = []
    for _ in range(4):
        y = big
        for _ in range(8):
            y = (y @ big) * 1e-3
        start = time.perf_counter()
        mx.eval(y)
        times.append(1e3 * (time.perf_counter() - start))
    return min(times[1:])


def step_ms(model, prompt, batch):
    cache = make_prompt_cache(model)
    tokens = mx.array([prompt] * batch)
    nxt = mx.argmax(model(tokens, cache=cache)[:, -1], axis=-1)
    mx.eval(nxt, [c.state for c in cache])
    times = []
    for _ in range(WARMUP + STEPS):
        start = time.perf_counter()
        nxt = mx.argmax(model(nxt[:, None], cache=cache)[:, -1], axis=-1)
        # MLX is lazy: nothing runs until eval. Force the tokens and the KV.
        mx.eval(nxt, [c.state for c in cache])
        times.append(1e3 * (time.perf_counter() - start))
    return statistics.median(times[WARMUP:])


def main():
    probe = gpu_probe_ms()
    model, tokenizer = load(MODEL)
    text = json.loads(
        (Path(__file__).parent / "spec_bench_sample.jsonl").read_text().splitlines()[0]
    )["turns"][0]
    prompt = (tokenizer.encode(text) * 20)[:CONTEXT]
    assert len(prompt) == CONTEXT
    step_ms(model, prompt, 1)  # load and compile before measuring
    rounds = [[step_ms(model, prompt, b) for b in BATCH_SIZES] for _ in range(ROUNDS)]
    print(f"gpu_probe_ms {probe:.1f}")
    for i, b in enumerate(BATCH_SIZES):
        ms = [r[i] for r in rounds]
        mean = statistics.mean(ms)
        print(f"rows {b:2d}  {mean:6.2f} ms  {1e3 * b / mean:6.1f} tok/s  rounds {ms}")
    out = {"gpu_probe_ms": probe, "context": CONTEXT, "rounds": rounds}
    (Path(__file__).parent / "results" / "row-cost-mlx.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
