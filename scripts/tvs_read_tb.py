"""Summarise Holosoma TensorBoard scalars for one run (local only).

Usage: python scripts/tvs_read_tb.py <holosoma run log dir> <out scalars.json>
"""
import glob, sys, json
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
d = sys.argv[1]
ea = EventAccumulator(d, size_guidance={"scalars": 0}); ea.Reload()
tags = ea.Tags()["scalars"]
print("n tags", len(tags))
out = {}
for t in tags:
    ev = ea.Scalars(t)
    out[t] = [(e.step, e.wall_time, e.value) for e in ev]
json.dump(out, open(sys.argv[2], "w"))
for t in sorted(tags):
    ev = out[t]
    if any(k in t for k in ("Episode/", "Train/", "Perf", "Loss", "Curriculum", "alpha", "fps", "steps")):
        print(f"{t:60s} n={len(ev):4d} first={ev[0][2]:.4g} last={ev[-1][2]:.4g} (step {ev[-1][0]})")
