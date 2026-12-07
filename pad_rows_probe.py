"""Does routing the MLP up/gate projections to MLX's 13-row kernel help decode?

qmm_alternatives_probe.py shows the 4096->12288 quantized matmul costs 400 us
at 12 rows but 208 us at 13: MLX switches kernel at 13 rows for that shape.
This pads those two projections to 13 rows when the batch has 7..12 rows and
times a real mlx_lm decode step with and without the padding. An experiment
to test the kernel-threshold reading, not a proposed change.
"""
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models import qwen3

from row_cost_mlx import MODEL, gpu_probe_ms, step_ms

LO, TARGET = 7, 13
stock = qwen3.MLP.__call__


def padded(self, x):
    b = x.shape[0]
    if not LO <= b < TARGET:
        return stock(self, x)
    xp = mx.concatenate([x, mx.zeros((TARGET - b, *x.shape[1:]), dtype=x.dtype)])
    return self.down_proj(nn.silu(self.gate_proj(xp)[:b]) * self.up_proj(xp)[:b])


def main():
    probe = gpu_probe_ms()
    model, tokenizer = load(MODEL)
    text = json.loads(
        (Path(__file__).parent / "spec_bench_sample.jsonl").read_text().splitlines()[0]
    )["turns"][0]
    prompt = (tokenizer.encode(text) * 20)[:200]
    step_ms(model, prompt, 1)
    print(f"gpu_probe_ms {probe:.1f}\nrows   stock  padded   change")
    for b in (6, 7, 8, 9, 10, 11, 12):
        times = {}
        for name, fn in (("stock", stock), ("padded", padded), ("stock2", stock)):
            qwen3.MLP.__call__ = fn
            times[name] = step_ms(model, prompt, b)
        base = (times["stock"] + times["stock2"]) / 2
        print(f"{b:4d} {base:7.2f} {times['padded']:7.2f} {100 * (times['padded'] / base - 1):+7.1f}%")
    qwen3.MLP.__call__ = stock


if __name__ == "__main__":
    main()
