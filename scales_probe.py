"""Does the dtype of scales/biases change the quantized matmul route? Same stack as dense_probe."""
import sys, time, statistics
import mlx.core as mx
from mlx_lm import load
D, H, REPS = 4096, 12288, 36
def mk(o, i, dt):
    w = mx.random.normal((o, i)) * 0.02
    wq, s, b = mx.quantize(w, group_size=64, bits=4); s, b = s.astype(dt), b.astype(dt); mx.eval(wq, s, b); return wq, s, b
def stack(ws):
    up, down, sq = ws
    mm = lambda x, w: mx.quantized_matmul(x, *w, transpose=True, group_size=64, bits=4)
    def f(x):
        for _ in range(REPS):
            for _ in range(4): x = mm(x, sq) * 0.5
            x = mm(mm(x, up) * mm(x, up) * 0.5, down) * 0.5
        return x
    return f
def t(f, x):
    mx.eval(f(x)); ts = []
    for _ in range(11):
        s = time.perf_counter(); mx.eval(f(x)); ts.append(1e3 * (time.perf_counter() - s))
    return statistics.median(ts)
print(mx.__version__)
if "--model" in sys.argv:
    m, _ = load("mlx-community/Qwen3-8B-4bit"); l = m.model.layers[0].mlp.up_proj
    print("real model: weight", l.weight.dtype, "scales", l.scales.dtype, "biases", l.biases.dtype, "group", l.group_size, "bits", l.bits)
fs = {dt: stack([mk(H, D, dt), mk(D, H, dt), mk(D, D, dt)]) for dt in (mx.float32, mx.float16, mx.bfloat16)}
print("rows  scales-f32  scales-f16  scales-bf16")
for b in (1, 4, 6, 8, 12, 16):
    x = (mx.random.normal((b, D)) * 0.02).astype(mx.bfloat16); mx.eval(x)
    print(f"{b:4d} " + " ".join(f"{t(f, x):10.2f}" for f in fs.values()))
