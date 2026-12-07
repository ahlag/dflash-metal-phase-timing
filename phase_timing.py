"""Per-phase wall time of one engine step, with and without DFlash drafting.

Local measurement tool, not for upstream. It wraps three existing boundaries
of the Metal model runner with wall-clock timers and adds NO GPU syncs:

  execute   execute_model: build the target forward and submit it
  target    _sample_tokens minus propose: mx.eval of logits (and tapped hidden
            states under speculation), sample, bookkeep
  propose   BlockDraftProposer.propose: write accepted features into the draft
            KV and run the draft block; ends in the proposer's own mx.eval
  other     the rest of the step: scheduler and engine time between calls

Measured 2026-12-05 (M5 Pro, Qwen3-8B-4bit): mx.async_eval inside
_start_paged_forward blocks for nearly the whole forward, so "execute" holds
most of the target forward and execute + target together is the verify cost.
The split between those two is not a clean boundary. Why async_eval blocks is
not yet traced.

The step also reports the scheduler's draft width, the execute_model
sub-calls, and time inside mx.eval / mx.async_eval / mx.synchronize.

FINE=1 adds one mx.eval after the draft KV write to split propose into
ingest and draft. That is an extra sync and changes the timing; report it
separately from the default run.

Usage (one engine per process):
  python phase_timing.py none
  python phase_timing.py redhat 7
  FINE=1 python phase_timing.py zlab 3
"""

import glob
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

HERE = Path(__file__).parent
HUB = Path.home() / ".cache/huggingface/hub"
SIZE = os.environ.get("SIZE", "8B")  # SIZE=4B has the z-lab draft only
DRAFTS = {
    "zlab": f"models--z-lab--Qwen3-{SIZE}-DFlash-b16",
    "redhat": f"models--RedHatAI--Qwen3-{SIZE}-speculator.dflash",
}
TARGET = f"mlx-community/Qwen3-{SIZE}-4bit"
OUTPUT_LEN = 128
PROMPTS_PER_BATCH_SIZE = 8  # batches per batch size
BATCH_SIZES = tuple(int(b) for b in os.environ.get("BATCH_SIZES", "1,4").split(","))
SUBPHASES = (
    "_reconcile_request_lifecycle",
    "_update_cached_request_blocks",
    "_collect_cached_requests",
    "_start_paged_forward",
)
MLX_CALLS = ("eval", "async_eval", "synchronize")
WARMUP_STEPS = 8  # per generate call: first-use compilation and prefill tail

arm = sys.argv[1]
k = int(sys.argv[2]) if len(sys.argv) > 2 else 0
fine = os.environ.get("FINE") == "1"

events: list[tuple[str, float, float, dict]] = []


def timed(name, fn, info=lambda *a, **kw: {}):
    def wrapper(*args, **kwargs):
        start, cpu = time.perf_counter(), time.thread_time()
        try:
            return fn(*args, **kwargs)
        finally:
            end = time.perf_counter()
            extra = info(*args, **kwargs)
            if name == "mx.async_eval":
                # Calling-thread CPU time: near wall = host-bound, near 0 = waiting.
                extra["async_eval_cpu"] = time.thread_time() - cpu
            events.append((name, start, end, extra))

    return wrapper


def install():
    import mlx.core as mx
    from vllm_metal.v1.block_draft_paged import BlockDraftPagedCache
    from vllm_metal.v1.block_draft_proposer import BlockDraftProposer
    from vllm_metal.v1.model_runner import MetalModelRunner

    def step_info(self, scheduler_output):
        counts = list(scheduler_output.num_scheduled_tokens.values())
        return {
            "rows": sum(counts),
            "max_rows": max(counts, default=0),
            "reqs": len(counts),
            "width": scheduler_output.num_spec_tokens_to_schedule or 0,
        }

    def propose_info(self, ctx):
        return {"emitted": sum(len(t) for t in ctx.decode_token_ids)}

    MetalModelRunner.execute_model = timed(
        "execute", MetalModelRunner.execute_model, step_info
    )
    MetalModelRunner._sample_tokens = timed("sample", MetalModelRunner._sample_tokens)
    BlockDraftProposer.propose = timed(
        "propose", BlockDraftProposer.propose, propose_info
    )
    # Sub-phases of execute_model, to see which call waits on the GPU.
    for sub in SUBPHASES:
        setattr(MetalModelRunner, sub, timed(sub, getattr(MetalModelRunner, sub)))
    # Time spent inside MLX's own evaluation calls, summed over the step.
    for fn in MLX_CALLS:
        setattr(mx, fn, timed("mx." + fn, getattr(mx, fn)))
    if fine:
        write = BlockDraftPagedCache.write_context

        def write_and_sync(self, *args, **kwargs):
            write(self, *args, **kwargs)
            mx.eval(*self.storage.buffers)

        BlockDraftPagedCache.write_context = timed("ingest", write_and_sync)


def steps():
    """Group events into engine steps; a step starts at each execute_model."""
    out, current = [], None
    for name, start, end, info in events:
        if name == "execute":
            if current:
                out.append(current)
            current = {"start": start, "execute": end - start, **info}
        elif current is not None:
            current[name] = current.get(name, 0.0) + end - start
            current.update(info)
            current["last"] = end
    if current:
        out.append(current)
    for step, nxt in zip(out, out[1:]):
        step["wall"] = nxt["start"] - step["start"]
    return out[:-1]  # the last step has no following start to close it


def summarize(all_steps, batch_size):
    # Decode-only steps schedule at most 1 + K rows per request. A prefill
    # chunk that small is rare; the warmup skip below drops the usual case.
    rows = [s for s in all_steps if 0 < s["max_rows"] <= 1 + k][WARMUP_STEPS:]
    if not rows:
        return None
    med = lambda key: 1e3 * statistics.median(s.get(key, 0.0) for s in rows)  # noqa: E731
    propose = med("propose")
    target = 1e3 * statistics.median(
        s.get("sample", 0.0) - s.get("propose", 0.0) for s in rows
    )
    wall = med("wall")
    # Without a drafter each request emits one token per decode step. Requests
    # finish at different steps under speculation, so divide by the requests
    # actually scheduled, not the nominal batch size.
    emitted = statistics.mean(s.get("emitted", s["reqs"]) / s["reqs"] for s in rows)
    total = sum(s.get("emitted", s["reqs"]) for s in rows)
    result = {
        "batch_size": batch_size,
        "steps": len(rows),
        "wall_ms": wall,
        "execute_ms": med("execute"),
        "target_ms": target,
        "propose_ms": propose,
        "other_ms": wall - med("execute") - target - propose,
        "tokens_per_step": emitted,
        "ms_per_token": wall / emitted,
        "tokens_per_s": total / sum(s["wall"] for s in rows),
    }
    result["async_eval_cpu_ms"] = med("async_eval_cpu")
    for key in ("width", "rows", "reqs"):
        result[key] = statistics.mean(s[key] for s in rows)
    for sub in SUBPHASES + tuple("mx." + fn for fn in MLX_CALLS):
        result[sub] = med(sub)
    if fine:
        result["ingest_ms"] = med("ingest")
        result["draft_ms"] = propose - result["ingest_ms"]
    return result


def gpu_probe_ms():
    """Fixed MLX workload; about 57 ms on a quiet M5 Pro (112 ms on 2026-12-05). A run where this
    doubles was taken in the slow state seen on 2026-12-05/06 and is suspect."""
    import mlx.core as mx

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


def host_state():
    """Memory headroom and load at start; other load on the machine skews timing."""
    out = lambda *cmd: subprocess.run(cmd, capture_output=True, text=True).stdout  # noqa: E731
    return {
        "memory_free": out("memory_pressure").strip().splitlines()[-1].split(": ")[-1],
        "swap": out("sysctl", "-n", "vm.swapusage").split("free")[0].strip(),
        "load_1m": os.getloadavg()[0],
        "gpu_probe_ms": gpu_probe_ms(),
    }


def main():
    host = host_state()
    install()
    from vllm import LLM, SamplingParams

    spec = None
    if arm != "none":
        path = glob.glob(str(HUB / DRAFTS[arm] / "snapshots/*/"))[0]
        spec = {"method": "dflash", "model": path, "num_speculative_tokens": k}
        if os.environ.get("SCHEDULE"):  # e.g. [[1,1,3],[2,4,0]]
            spec["num_speculative_tokens_per_batch_size"] = json.loads(
                os.environ["SCHEDULE"]
            )
    llm = LLM(
        model=TARGET,
        max_model_len=4096,
        max_num_seqs=max(4, *BATCH_SIZES),
        max_num_batched_tokens=2048,
        enable_prefix_caching=False,
        generation_config="vllm",
        speculative_config=spec,
    )
    params = SamplingParams(
        temperature=0, max_tokens=OUTPUT_LEN, ignore_eos=True, seed=0
    )
    prompts = [
        json.loads(line)["turns"][0]
        for line in (HERE / "spec_bench_sample.jsonl").read_text().splitlines()
    ]
    llm.generate(prompts[:1], params)  # load and compile before measuring

    results = []
    for batch_size in BATCH_SIZES:
        measured = []
        for i in range(PROMPTS_PER_BATCH_SIZE):
            events.clear()
            llm.generate(prompts[i * batch_size : (i + 1) * batch_size], params)
            measured.extend(steps())
        summary = summarize(measured, batch_size)
        if summary:
            summary["host"] = host
            results.append(summary)
            print(json.dumps({k_: v if k_ == "host" else round(v, 2) for k_, v in summary.items()}))
    name = f"phase-{arm}" + (f"-k{k}" if k else "") + ("-fine" if fine else "")
    name += "-sched" if os.environ.get("SCHEDULE") else ""
    name += os.environ.get("RUN", "")  # e.g. RUN=-main-r1 keeps repeats apart
    (HERE / "results" / f"{name}.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
