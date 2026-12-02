"""Plot results folders that use the shared results/ CSV schema.

Examples (from the repo root):
  python results/fastsac_ppo_mjwarp/plot_results.py results/fastsac_ppo_mjwarp
  python results/fastsac_ppo_mjwarp/plot_results.py results/fastsac_ppo_mjwarp --methods FastSAC PPO
  python results/fastsac_ppo_mjwarp/plot_results.py results/fastsac_ppo_mjwarp results/fastsac_cma_es --x steps

Writes <out>/checkpoint_evaluation.png (frozen eval, mean ± std over seeds) and <out>/training_curves.png.
--x wall uses checkpoint_wall_clock_s (only in folders that have it); --x steps uses simulator_steps.
Episode scores are divided by 50 to give the 0-1 tracking score (episode_score = 0-1 score / 0.02 s).
"""

import argparse
import os
import warnings

import matplotlib

matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=RuntimeWarning)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EVAL = [("linear_velocity_episode_score", "Linear velocity tracking (0-1)", 1 / 50),
        ("angular_velocity_episode_score", "Angular velocity tracking (0-1)", 1 / 50),
        ("mean_episode_duration_s", "Episode duration (s, max 20)", 1),
        ("fall_fraction", "Fall fraction", 1)]
CURVES = [("linear_velocity_tracking_reward", "Linear tracking reward (train log)"),
          ("yaw_tracking_reward", "Yaw tracking reward (train log)"),
          ("mean_episode_duration_s", "Mean episode duration (s, train log)")]


def load(folders, name):
    dfs = []
    for f in folders:
        p = os.path.join(f, name)
        if os.path.exists(p):
            d = pd.read_csv(p)
            tag = os.path.basename(os.path.normpath(f))
            d["label"] = d["method"] + (f" [{tag}]" if len(folders) > 1 else "")
            dfs.append(d)
    return pd.concat(dfs, ignore_index=True) if dfs else None


def mean_std(ax, d, x, y, scale, label):
    g = d.groupby(x)[y].agg(["mean", "std", "count"]).reset_index().sort_values(x)
    g = g[g["count"] >= max(1, d["training_seed"].nunique() // 2)]
    m, s = g["mean"] * scale, g["std"].fillna(0) * scale
    line, = ax.plot(g[x], m, lw=2, label=label)
    ax.fill_between(g[x], m - s, m + s, color=line.get_color(), alpha=0.2, lw=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--methods", nargs="*", help="only plot these method names")
    ap.add_argument("--x", choices=["wall", "steps"], default="wall")
    ap.add_argument("--out", default=None, help="output dir (default: first folder)")
    a = ap.parse_args()
    out = a.out or a.folders[0]

    ev = load(a.folders, "checkpoint_evaluation.csv")
    if ev is not None:
        ev = ev[ev["evaluation_case"].str.contains("training conditions") &
                ~ev["evaluation_case"].str.contains("flat ground")]
        if a.methods:
            ev = ev[ev["method"].isin(a.methods)]
        if a.x == "wall" and "checkpoint_wall_clock_s" in ev:
            ev = ev.dropna(subset=["checkpoint_wall_clock_s"]).copy()
            # checkpoints are saved at the same iteration across seeds; average x per iteration
            ev["x"] = ev.groupby(["label", "checkpoint_iteration"])["checkpoint_wall_clock_s"].transform("mean") / 60
            xl = "Elapsed time including startup (minutes)"
        else:
            ev = ev.assign(x=ev["simulator_steps"] / 1e6)
            xl = "Simulator steps (millions)"
        fig, axes = plt.subplots(1, len(EVAL), figsize=(5 * len(EVAL), 4))
        for ax, (col, yl, sc) in zip(axes, EVAL):
            for lab, d in ev.groupby("label", sort=False):
                mean_std(ax, d, "x", col, sc, lab)
            ax.set_xlabel(xl), ax.set_ylabel(yl), ax.grid(alpha=0.3)
        axes[0].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "checkpoint_evaluation.png"), dpi=150)
        print("wrote", os.path.join(out, "checkpoint_evaluation.png"))

    tc = load(a.folders, "training_curves.csv")
    if tc is not None:
        if a.methods:
            tc = tc[tc["method"].isin(a.methods)]
        xcol, xl = ("wall_seconds_since_writer_start", "Seconds since log writer start") if a.x == "wall" \
            else ("simulator_steps", "Simulator steps")
        fig, axes = plt.subplots(1, len(CURVES), figsize=(5 * len(CURVES), 4))
        for ax, (col, yl) in zip(axes, CURVES):
            for lab, d in tc.groupby("label", sort=False):
                grid = np.linspace(0, d[xcol].max(), 200)
                ys = np.array([np.interp(grid, s[xcol], s[col], left=np.nan, right=np.nan)
                               for _, s in d.groupby("training_seed")])
                m, sd = np.nanmean(ys, 0), np.nanstd(ys, 0)
                line, = ax.plot(grid, m, lw=2, label=lab)
                ax.fill_between(grid, m - sd, m + sd, color=line.get_color(), alpha=0.2, lw=0)
            ax.set_xlabel(xl), ax.set_ylabel(yl), ax.grid(alpha=0.3)
        axes[0].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "training_curves.png"), dpi=150)
        print("wrote", os.path.join(out, "training_curves.png"))


if __name__ == "__main__":
    main()
