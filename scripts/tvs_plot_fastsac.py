"""Figure + summary table for the 15-min Holosoma FastSAC run (mjwarp). Reads docs/train_vs_search/fastsac/ (or $TVS_DATA/fastsac)."""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = os.environ.get("TVS_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "train_vs_search")
D = os.path.join(DATA, "fastsac")
S = json.load(open(os.path.join(D, "scalars.json")))
t0 = float(open(os.path.join(D, "t_start")).read())
INK, MUTED, GRID, BLUE = "#1f2328", "#59636e", "#e6e8eb", "#2a6fdb"


def series(tag):
    ev = S[tag]
    return [(w - t0) / 60 for _, w, _ in ev], [v for _, _, v in ev], [s for s, _, _ in ev]


# wall-clock time of each checkpoint = time of the logged step closest to it
steps_wall = {s: (w - t0) / 60 for s, w, _ in S["Train/mean_episode_length"]}
ev = []
for f in sorted(glob.glob(os.path.join(D, "eval", "model_*.json"))):
    it = int(os.path.basename(f)[6:13])
    r = json.load(open(f))
    near = min(steps_wall, key=lambda s: abs(s - it))
    ev.append((it, steps_wall[near], r))

fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
panels = [
    ("training: mean episode length (s, of 20)", *series("Train/mean_episode_length")[:2], 1 / 50),
    ("training: lin-vel tracking reward term", *series("Episode/rew_tracking_lin_vel")[:2], 1),
]
for ax, (title, x, y, k) in zip(axes[:2], panels):
    ax.plot(x, [v * k for v in y], color=BLUE, lw=2)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel("wall-clock (min, incl. startup)", color=MUTED)
xe = [e[1] for e in ev]
for ax, key, title, k in ((axes[2], "fall_rate", "eval: falls (% of 1,024 episodes)", 100),
                          (axes[3], "lin_vel_err_mps_median", "eval: lin-vel tracking error (m/s, median)", 1)):
    ax.plot(xe, [e[2][key] * k for e in ev], "o-", color=BLUE, lw=2, ms=8, mec="white", mew=2)
    for x, e in zip(xe, ev):
        if e[0] in (1000, 7000):
            first = e[0] == 1000
            ax.annotate(f"{e[0] // 1000}k it", (x, e[2][key] * k), textcoords="offset points",
                        xytext=(-9, 0) if first else (0, 9), ha="right" if first else "center",
                        va="center" if first else "bottom", fontsize=8, color=MUTED)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel("wall-clock at checkpoint (min)", color=MUTED)
for ax in axes:
    ax.set_xlim(0, 15.2)
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
axes[2].set_ylim(0, 105)
fig.suptitle("FastSAC, G1 29-DoF velocity tracking, MuJoCo Warp, 4,096 envs, seed 1, 15-min budget",
             fontsize=11, color=INK, x=0.01, ha="left")
fig.tight_layout()
os.makedirs(os.path.join(D, "figures"), exist_ok=True)
fig.savefig(os.path.join(D, "figures", "fastsac_15min.png"), dpi=140, facecolor="white")

with open(os.path.join(D, "eval_summary.csv"), "w") as f:
    keys = ["fall_rate", "survival_s_mean", "lin_vel_err_mps_median", "ang_vel_err_radps_median", "cmd_speed_mps_mean"]
    f.write("iteration,wall_min," + ",".join(keys) + "\n")
    for it, w, r in ev:
        f.write(f"{it},{w:.2f}," + ",".join(f"{r[k]:.4g}" for k in keys) + "\n")
print(open(os.path.join(D, "eval_summary.csv")).read())
last = {t: S[t][-1] for t in ("Train/num_samples", "Train/mean_episode_length", "Perf/total_fps")}
print({t: (v[0], round((v[1] - t0) / 60, 2), v[2]) for t, v in last.items()})
print("first logged step at min", round((S["Train/num_samples"][0][1] - t0) / 60, 2))
