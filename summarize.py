"""Print median (min-max) throughput and median phase times per arm from results/."""
import glob
import json
import re
import statistics as st
import sys
from collections import defaultdict

tag = sys.argv[1] if len(sys.argv) > 1 else "-v2-r"  # "-4b-v2-r" for Qwen3-4B, "-fine-main-r" for the FINE split
runs = defaultdict(list)
for path in glob.glob(f"results/phase-*{tag}[0-9].json"):
    arm = re.sub(rf"{tag}\d$", "", path.split("phase-")[1][:-5])
    if tag == "-v2-r" and arm.endswith("-4b"):
        continue
    for row in json.load(open(path)):
        runs[(arm, row["batch_size"])].append(row)

for batch in (1, 4):
    print(f"\nbatch {batch}\narm | runs | tok/s median (min-max) | verify ms | draft ms | tokens/step")
    for arm in sorted({a for a, b in runs if b == batch}):
        rows = runs[(arm, batch)]
        tps = [r["tokens_per_s"] for r in rows]
        med = lambda key: st.median(r[key] for r in rows)  # noqa: E731
        print(
            f"{arm} | {len(rows)} | {st.median(tps):.1f} ({min(tps):.1f}-{max(tps):.1f}) | "
            f"{med('execute_ms') + med('target_ms'):.1f} | {med('propose_ms'):.1f} | "
            f"{med('tokens_per_step'):.2f}"
        )
