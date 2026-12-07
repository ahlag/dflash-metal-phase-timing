"""Same layer stack as qmm_shape_probe, 4-bit quantized vs dense bf16 weights, by row count."""
import time, statistics
import mlx.core as mx
D, H, REPS = 4096, 12288, 36
def mk(o, i):
    w = mx.random.normal((o, i)) * 0.02
    qw = mx.quantize(w, group_size=64, bits=4); wd = w.astype(mx.bfloat16); mx.eval(*qw, wd); return qw, wd
up, down, sq = mk(H, D), mk(D, H), mk(D, D)
qmm = lambda x, w: mx.quantized_matmul(x, *w[0], transpose=True, group_size=64, bits=4)
dmm = lambda x, w: x @ w[1].T
def f(x, mm):
    for _ in range(REPS):
        for _ in range(4): x = mm(x, sq) * 0.5
        x = mm(mm(x, up) * mm(x, up) * 0.5, down) * 0.5
    return x
def t(x, mm):
    mx.eval(f(x, mm)); ts = []
    for _ in range(15):
        s = time.perf_counter(); mx.eval(f(x, mm)); ts.append(1e3 * (time.perf_counter() - s))
    return statistics.median(ts)
print("rows  4bit   dense-bf16")
for b in (1, 2, 4, 5, 6, 8, 10, 12, 16, 24, 32):
    x = (mx.random.normal((b, D)) * 0.02).astype(mx.bfloat16); mx.eval(x)
    print(f"{b:4d} {t(x, qmm):6.2f} {t(x, dmm):8.2f}")
