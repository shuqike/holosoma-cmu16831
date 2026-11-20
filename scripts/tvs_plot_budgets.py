"""Falls vs wall-clock budget for FastSAC and gait CMA-ES, all seeds (output of tvs_eval_budgets.sh).

Usage: python scripts/tvs_plot_budgets.py [<eval dir to copy in, e.g. $TVS_RUNS/budgets>]
Reads/writes docs/train_vs_search/budgets/ (or $TVS_DATA/budgets): JSONs, budgets_summary.csv, falls_vs_budget.png
"""
import glob
import json
import os
import re
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("TVS_DATA") or os.path.join(HERE, "..", "docs", "train_vs_search")
D = os.path.join(DATA, "budgets")
os.makedirs(D, exist_ok=True)
if len(sys.argv) > 1:
    for f in glob.glob(os.path.join(sys.argv[1], "*.json")) + glob.glob(os.path.join(sys.argv[1], "checkpoints.txt")):
        shutil.copy(f, D)

TESTS = [("random", "random commands,\nrough + pushes"), ("fixed_train", "fixed commands,\nrough + pushes"),
         ("fixed_flat", "fixed commands,\nflat, no pushes")]
METHODS = [("fastsac", "FastSAC", "#2a6fdb"), ("cma", "CMA-ES gait (24 params)", "#2e8b57")]
INK, MUTED, GRID = "#1f2328", "#59636e", "#e6e8eb"


def falls(r):
    if "groups" in r:  # fixed-command result: pool the command groups
        g = r["groups"].values()
        return sum(v["fall_rate"] * v["n"] for v in g) / sum(v["n"] for v in g)
    return r["fall_rate"]


rows = []  # method, seed, budget_s, test, falls, survival_s
for f in sorted(glob.glob(os.path.join(D, "*_seed*_*s_*.json"))):
    m = re.match(r"(fastsac|cma)_seed(\d+)_(\d+)s_(random|fixed_train|fixed_flat)\.json", os.path.basename(f))
    if not m:
        continue
    r = json.load(open(f))
    surv = r["survival_s_mean"] if "groups" not in r else (
        sum(v["survival_s_mean"] * v["n"] for v in r["groups"].values()) / sum(v["n"] for v in r["groups"].values()))
    rows.append((m[1], int(m[2]), int(m[3]), m[4], falls(r), surv))

with open(os.path.join(D, "budgets_summary.csv"), "w") as f:
    f.write("method,seed,budget_s,test,fall_rate,survival_s_mean\n")
    for r in rows:
        f.write(",".join(str(x) for x in r[:4]) + f",{r[4]:.4f},{r[5]:.3f}\n")

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, (test, title) in zip(axes, TESTS):
    for key, label, col in METHODS:
        sel = [r for r in rows if r[0] == key and r[3] == test]
        budgets = sorted({r[2] for r in sel})
        if not budgets:
            continue
        mean = [100 * sum(r[4] for r in sel if r[2] == b) / len([r for r in sel if r[2] == b]) for b in budgets]
        ax.plot([b / 60 for b in budgets], mean, "-", color=col, lw=2, label=label)
        ax.scatter([r[2] / 60 for r in sel], [100 * r[4] for r in sel], s=36, color=col, edgecolor="white",
                   linewidth=1.5, zorder=3)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel("wall-clock budget (min, incl. startup)", color=MUTED)
    ax.set_xticks([15, 30, 60])
    ax.set_ylim(-3, 105)
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
axes[0].set_ylabel("falls (% of 1,024 episodes of 20 s)", color=MUTED)
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper right", ncol=2)
n_seeds = len({r[1] for r in rows})
fig.suptitle(f"Falls vs compute budget, G1, MuJoCo Warp, 4,096 envs; line = mean, dots = {n_seeds} seeds",
             fontsize=11, color=INK, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(os.path.join(D, "falls_vs_budget.png"), dpi=140, facecolor="white")

for key, label, _ in METHODS:
    for test, _ in TESTS:
        for b in sorted({r[2] for r in rows}):
            v = [r[4] for r in rows if r[0] == key and r[3] == test and r[2] == b]
            if v:
                print(f"{label:24s} {test:12s} {b // 60:3d} min  falls mean {100 * sum(v) / len(v):5.1f} %  "
                      f"range {100 * min(v):5.1f}-{100 * max(v):5.1f} %  n={len(v)}")
