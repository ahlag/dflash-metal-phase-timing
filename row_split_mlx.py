"""Split one plain-mlx_lm decode step by row count: which part gets expensive?

Three timings per batch size B, each a median over STEPS after WARMUP:

  full     one-token decode step with a 200-token KV cache (row_cost_mlx)
  blocks   all 36 blocks on a random (B, 1, hidden) input with the attention
           math removed: norms, q/k/v/o projections, MLP. These are the
           4-bit quantized linears.
  head     the output projection to the vocabulary plus argmax

full - blocks - head is what is left: attention over the context (RoPE,
q/k norms, scaled dot product, KV append) and the embedding lookup. The
pieces run as separate graphs, so the remainder is approximate.
"""

import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load

from row_cost_mlx import MODEL, gpu_probe_ms, step_ms

WARMUP, STEPS = 5, 30
BATCH_SIZES = range(1, 13)


def median_ms(fn):
    times = []
    for _ in range(WARMUP + STEPS):
        start = time.perf_counter()
        mx.eval(fn())  # MLX is lazy: force the outputs inside the timer
        times.append(1e3 * (time.perf_counter() - start))
    return statistics.median(times[WARMUP:])


def blocks_without_attention(model, x):
    kv = []
    for layer in model.model.layers:
        attn = layer.self_attn
        h = layer.input_layernorm(x)
        kv += [attn.k_proj(h), attn.v_proj(h)]
        x = x + attn.o_proj(attn.q_proj(h))  # stands in for the attention output
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    return [x, *kv]


def main():
    probe = gpu_probe_ms()
    model, tokenizer = load(MODEL)
    text = json.loads(
        (Path(__file__).parent / "spec_bench_sample.jsonl").read_text().splitlines()[0]
    )["turns"][0]
    prompt = (tokenizer.encode(text) * 20)[:200]
    step_ms(model, prompt, 1)  # load and compile before measuring
    hidden = model.args.hidden_size
    dtype = model.model.embed_tokens(mx.array([[0]])).dtype
    print("hidden dtype", dtype)
    rows = []
    print(f"gpu_probe_ms {probe:.1f}")
    print("rows   full  blocks   head   rest")
    for b in BATCH_SIZES:
        # Match the real hidden-state dtype; float32 input makes the linears slower.
        x = (mx.random.normal((b, 1, hidden)) * 0.02).astype(dtype)
        mx.eval(x)
        full = step_ms(model, prompt, b)
        blocks = median_ms(lambda: blocks_without_attention(model, x))
        head = median_ms(lambda: mx.argmax(model.lm_head(x)[:, -1], axis=-1))
        rows.append({"rows": b, "full": full, "blocks": blocks, "head": head})
        print(f"{b:4d} {full:6.2f} {blocks:7.2f} {head:6.2f} {full - blocks - head:6.2f}")
    out = {"gpu_probe_ms": probe, "rows": rows}
    (Path(__file__).parent / "results" / "row-split-mlx.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
