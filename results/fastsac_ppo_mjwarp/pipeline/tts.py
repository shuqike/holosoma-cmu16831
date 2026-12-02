import csv, collections, numpy as np, sys
rows = list(csv.DictReader(open(sys.argv[1])))
runs = collections.defaultdict(list)
for r in rows: runs[r["run"]].append((float(r["wall_min"]), float(r["fall_fraction"]), float(r["transitions"])))
groups = collections.defaultdict(list)
for run, v in runs.items():
    v.sort(); w, f, t = map(np.array, zip(*v))
    i = np.argmax(f < 0.1) if (f < 0.1).any() else None
    groups[run.rsplit("_s", 1)[0]].append((w[i], t[i] / 1e6) if i is not None else (np.nan, np.nan))
out = ["| Setting | Time to <10% falls (min) | Transitions (M) |", "|---|---|---|"]
for g in ["fastsac", "ppo", "fastsac_upd4", "fastsac_upd16", "fastsac_lr1e-4", "fastsac_lr1e-3"]:
    a = np.array(groups[g]); out.append(f"| {g} | {np.nanmean(a[:,0]):.1f} ± {np.nanstd(a[:,0], ddof=1):.1f} | {np.nanmean(a[:,1]):.0f} |")
print("\n".join(out)); open(sys.argv[2], "w").write("\n".join(out) + "\n")
