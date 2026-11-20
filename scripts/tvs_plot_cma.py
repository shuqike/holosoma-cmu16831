"""Plot the Holosoma CMA-ES runs (linear and gait) next to FastSAC (same env, same budget).

Reads docs/train_vs_search/{fastsac,cma_linear,cma_gait}/ (or $TVS_DATA). To first copy fresh run outputs in, pass the
run directories: python scripts/tvs_plot_cma.py [<linear run dir> <gait run dir>]
"""
import glob
import json
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("TVS_DATA") or os.path.join(HERE, "..", "docs", "train_vs_search")
D = os.path.join(RES, "cma_linear")
DG = os.path.join(RES, "cma_gait")


def collect(src, dst):
    os.makedirs(os.path.join(dst, "eval"), exist_ok=True)
    for f in ("cma_log.json", "cma_state.json", "gpu.csv", "t_start", "t_end"):
        shutil.copy(os.path.join(src, f), dst)
    for f in glob.glob(os.path.join(src, "eval", "*.json")):
        shutil.copy(f, os.path.join(dst, "eval"))


if len(sys.argv) == 3:
    collect(sys.argv[1], D)
    collect(sys.argv[2], DG)
LG = json.load(open(os.path.join(DG, "cma_log.json")))
L = json.load(open(os.path.join(D, "cma_log.json")))
S = json.load(open(os.path.join(RES, "fastsac", "scalars.json")))
t0 = float(open(os.path.join(RES, "fastsac", "t_start")).read())
INK, MUTED, GRID, BLUE, ORANGE = "#1f2328", "#59636e", "#e6e8eb", "#2a6fdb", "#d9822b"

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
ax = axes[0]
ep = S["Train/mean_episode_length"]
ax.plot([(w - t0) / 60 for _, w, _ in ep], [v / 50 for _, _, v in ep], color=BLUE, lw=2)
GREEN = "#2e8b57"
ax.plot([r["wall_s"] / 60 for r in L], [r["surv_s_median"] for r in L], color=ORANGE, lw=2)
ax.plot([r["wall_s"] / 60 for r in LG], [r["surv_s_median"] for r in LG], color=GREEN, lw=2)
ax.text(10.5, 15.5, "FastSAC", color=BLUE, fontsize=9)
ax.text(6.2, 3.6, "CMA-ES, gait + balance feedback (24 params)", color=GREEN, fontsize=8.5)
ax.text(6.2, 2.4, "CMA-ES, linear policy (2,929 params)", color=ORANGE, fontsize=8.5)
ax.set_title("training: time before falling (s)", fontsize=10, color=INK, loc="left")
ax.set_xlabel("wall-clock (min, incl. startup)", color=MUTED)
ax.set_ylim(0, 20.5)
ax2 = axes[1]
cats = ["random commands,\nrough + pushes", "fixed commands,\nrough + pushes", "fixed commands,\nflat, no pushes"]
fs = [json.load(open(os.path.join(RES, "fastsac", "eval", "model_0007000.json")))["fall_rate"]]
for c in ("train", "flat"):
    g = json.load(open(os.path.join(RES, "fastsac", "eval_fixed", f"model_0007000_{c}.json")))["groups"]
    fs.append(sum(v["fall_rate"] * v["n"] for v in g.values()) / sum(v["n"] for v in g.values()))
cm = [json.load(open(os.path.join(D, "eval", "random_mean.json")))["fall_rate"]]
for c in ("train", "flat"):
    g = json.load(open(os.path.join(D, "eval", f"fixed_mean_{c}.json")))["groups"]
    cm.append(sum(v["fall_rate"] * v["n"] for v in g.values()) / sum(v["n"] for v in g.values()))
cg = [json.load(open(os.path.join(DG, "eval", "random_mean.json")))["fall_rate"]]
for c in ("train", "flat"):
    g = json.load(open(os.path.join(DG, "eval", f"fixed_mean_{c}.json")))["groups"]
    cg.append(sum(v["fall_rate"] * v["n"] for v in g.values()) / sum(v["n"] for v in g.values()))
x = range(3)
for off, vals, col, lab in ((-0.27, fs, BLUE, "FastSAC (final, 7k it)"), (0.0, cm, ORANGE, "CMA-ES linear (final mean)"),
                            (0.27, cg, GREEN, "CMA-ES gait (final mean)")):
    ax2.bar([i + off for i in x], [100 * v for v in vals], 0.25, color=col, label=lab)
    for i in x:
        ax2.text(i + off, 100 * vals[i] + 2, f"{100 * vals[i]:.0f}%", ha="center", fontsize=7, color=INK)
ax2.set_xticks(list(x)); ax2.set_xticklabels(cats, fontsize=8)
ax2.set_ylim(0, 135)
ax2.set_yticks([0, 20, 40, 60, 80, 100])
ax2.set_title("evaluation: falls (% of 1,024 episodes of 20 s)", fontsize=10, color=INK, loc="left")
ax2.legend(frameon=False, fontsize=7, loc="upper left", ncol=3)
for a in axes:
    a.grid(color=GRID, lw=0.8); a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a.spines[s].set_color(GRID)
    a.tick_params(colors=MUTED, labelsize=8)
axes[1].grid(axis="x", visible=False)
fig.suptitle("Train vs search in the same Holosoma environment: G1, MuJoCo Warp, 4,096 envs, seed 1, 15-min budget",
             fontsize=11, color=INK, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(os.path.join(RES, "train_vs_search_15min.png"), dpi=140, facecolor="white")
print("FastSAC falls", [round(v, 3) for v in fs], "CMA falls", [round(v, 3) for v in cm], "gait", [round(v, 3) for v in cg])
print("gens", len(L), "env_steps", L[-1]["env_steps"], "first gen at", round(L[0]["wall_s"], 1), "s")
