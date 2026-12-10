"""Is target-only's high TTFT under closed-loop load caused by synchronized arrivals?

With a fixed output length and no drafting, all C requests finish on the same step, so
the next C arrive together and prefill together. Vary the output length and they stagger.
Usage: python ttft_sync_probe.py <fixed|varied> [concurrency]   (server on :8000, model "bench")
"""
import asyncio, json, random, statistics, sys, time
from pathlib import Path
import aiohttp

mode, conc = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4
prompts = [json.loads(l)["turns"][0] for l in (Path(__file__).parent.parent / "spec_bench_sample.jsonl").read_text().splitlines()]
rng = random.Random(0)
N = int(sys.argv[3]) if len(sys.argv) > 3 else 12 * conc
lengths = [128 if mode == "fixed" else rng.randint(64, 192) for _ in range(N)]
ttfts, starts, tokens = [], [], 0

async def worker(session, queue):
    global tokens
    while queue:
        i = queue.pop()
        body = dict(model="bench", prompt=prompts[i], max_tokens=lengths[i], temperature=0, ignore_eos=True, stream=True)
        t0 = time.perf_counter(); first = None
        async with session.post("http://127.0.0.1:8000/v1/completions", json=body) as r:
            async for line in r.content:
                if first is None and line.startswith(b"data: {"):
                    first = time.perf_counter()
        starts.append(t0); ttfts.append(first - t0); tokens += lengths[i]

async def main():
    async with aiohttp.ClientSession() as s:
        await asyncio.gather(*(worker(s, list(range(conc))[:0] or q) for q in [list(range(N))[::-1]] * conc))

t = time.perf_counter(); asyncio.run(main()); dur = time.perf_counter() - t
starts.sort()
gaps = [b - a for a, b in zip(starts, starts[1:])]
together = sum(g < 0.02 for g in gaps) / len(gaps)  # share of arrivals within 20 ms of the previous one
print(json.dumps(dict(mode=mode, conc=conc, n=len(ttfts), median_ttft_ms=round(1e3 * statistics.median(ttfts)),
      p90_ttft_ms=round(1e3 * sorted(ttfts)[int(.9 * len(ttfts))]), tok_s=round(tokens / dur, 1), arrivals_within_20ms=round(together, 2))))
