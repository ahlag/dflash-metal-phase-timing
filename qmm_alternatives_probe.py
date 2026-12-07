"""Per-shape cost of 4-bit quantized_matmul by row count, against two alternatives.

For each layer shape in Qwen3-8B (square 4096->4096, up 4096->12288,
down 12288->4096), time CALLS chained-free calls at M rows:

  qmm     mx.quantized_matmul (what the model runs)
  dequant mx.dequantize the weight inside the timer, then a dense matmul
  dense   dense bf16 matmul with a pre-dequantized weight (lower bound,
          needs 4x the weight memory)
"""
import statistics, time
import mlx.core as mx

CALLS, GS, BITS = 60, 64, 4
SHAPES = {"square": (4096, 4096), "up": (12288, 4096), "down": (4096, 12288)}

def t(fn):
    mx.eval(fn()); ts = []
    for _ in range(9):
        s = time.perf_counter(); mx.eval(fn()); ts.append(1e3 * (time.perf_counter() - s))
    return statistics.median(ts) / CALLS * 1e3  # microseconds per call

print(mx.__version__)
for name, (o, i) in SHAPES.items():
    w = mx.random.normal((o, i)) * 0.02
    wq, sc, bi = mx.quantize(w, group_size=GS, bits=BITS)
    wd = mx.dequantize(wq, sc, bi, group_size=GS, bits=BITS).astype(mx.bfloat16)
    mx.eval(wq, sc, bi, wd)
    print(f"\n{name} {i}->{o}   microseconds per call\nrows     qmm  dequant    dense")
    for m in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 16, 24, 32):
        x = (mx.random.normal((m, i)) * 0.02).astype(mx.bfloat16); mx.eval(x)
        qmm = lambda: [mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=GS, bits=BITS) for _ in range(CALLS)]
        deq = lambda: [x @ mx.dequantize(wq, sc, bi, group_size=GS, bits=BITS).astype(mx.bfloat16).T for _ in range(CALLS)]
        den = lambda: [x @ wd.T for _ in range(CALLS)]
        print(f"{m:4d} {t(qmm):7.0f} {t(deq):8.0f} {t(den):8.0f}")
