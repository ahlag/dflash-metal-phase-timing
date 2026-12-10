"""Print target-only TTFT and K=3 gain, fixed vs varied output length, from results/results.jsonl."""
import json, statistics as st
from collections import defaultdict
from pathlib import Path

d = defaultdict(list)
for line in (Path(__file__).parent / "results/results.jsonl").read_text().splitlines():
    x = json.loads(line); r = x["res"]; d[(x["pair"], x["arm"], r["conc"], r["mode"])].append(r)
g = lambda p, a, c, m, k: st.mean(x[k] for x in d[(p, a, c, m)])
print("pair conc | none TTFT fixed/varied ms | K=3 gain fixed/varied | arrivals<20ms fixed/varied")
for p in ["8b", "4b"]:
    for c in [1, 2, 4, 8]:
        gain = lambda m: 100 * (g(p, "k3", c, m, "tok_s") / g(p, "none", c, m, "tok_s") - 1)
        print(f"{p} {c} | {g(p,'none',c,'fixed','median_ttft_ms'):.0f}/{g(p,'none',c,'varied','median_ttft_ms'):.0f}"
              f" | {gain('fixed'):+.1f}%/{gain('varied'):+.1f}%"
              f" | {g(p,'none',c,'fixed','arrivals_within_20ms'):.2f}/{g(p,'none',c,'varied','arrivals_within_20ms'):.2f}")
