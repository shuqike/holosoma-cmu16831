"""Aggregate MuJoCo Warp runs: training curves (TensorBoard) and frozen checkpoint evaluations.

Groups are run-name prefixes; seeds are discovered from ~/exp/mj/runs/<prefix>_s<seed>.
Outputs (to <out>):
  main_frozen_eval.png        FastSAC vs PPO, frozen deterministic eval of every checkpoint
  main_training_curves.png    FastSAC vs PPO, training-log curves (stochastic policy)
  sweep_frozen_eval.png       FastSAC hyperparameter sweep, frozen eval
  summary.json, summary.md    numbers at the last checkpoint of each run, mean ± std over seeds
  frozen_eval_all.csv         every evaluated checkpoint with run, seed, wall-clock and transitions

Usage: python analyze_mj.py <out_dir>
"""

import csv
import glob
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

HOME = os.path.expanduser("~")
RUNS = f"{HOME}/exp/mj/runs"
EVAL = f"{HOME}/exp/mj/eval"
LOGS = f"{HOME}/holosoma-team/logs/hv-g1-manager"
NUM_ENVS = 4096
PPO_STEPS_PER_ITER = 24

MAIN = [("fastsac", "FastSAC", "#2a6fdb"), ("ppo", "PPO", "#e0731b")]
SWEEP = [("fastsac", "FastSAC default (8 updates, lr 3e-4)", "#2a6fdb"),
         ("fastsac_upd4", "4 updates/step", "#7fb2f0"),
         ("fastsac_upd16", "16 updates/step", "#123f8c"),
         ("fastsac_lr1e-4", "lr 1e-4", "#2e9e5b"),
         ("fastsac_lr1e-3", "lr 1e-3", "#c23b75")]
EVAL_METRICS = [("lin_score", "Linear velocity tracking score (0-1)"),
                ("ang_score", "Angular velocity tracking score (0-1)"),
                ("episode_s", "Episode duration (s, max 20)"),
                ("fall_fraction", "Fall fraction (first episode)")]
TB_METRICS = [("Episode/rew_tracking_lin_vel", "Linear velocity tracking reward", 1.0),
              ("Episode/rew_tracking_ang_vel", "Angular velocity tracking reward", 1.0),
              ("Train/mean_episode_length", "Mean episode duration (s)", 0.02)]


def seeds_of(prefix):
    out = []
    for d in glob.glob(f"{RUNS}/{prefix}_s*"):
        m = re.fullmatch(re.escape(prefix) + r"_s(\d+)", os.path.basename(d))
        if m and os.path.exists(f"{d}/end_time.txt"):
            out.append(int(m.group(1)))
    return sorted(out)


def log_dir(name):
    ds = sorted(glob.glob(f"{LOGS}/*-{name}-locomotion"))
    return ds[-1] if ds else None


def transitions(prefix, it):
    return it * NUM_ENVS * (PPO_STEPS_PER_ITER if prefix.startswith("ppo") else 1)


def load_eval(prefix, seed):
    name = f"{prefix}_s{seed}"
    f = f"{EVAL}/{name}/frozen_eval.csv"
    if not os.path.exists(f):
        return None
    t0 = float(open(f"{RUNS}/{name}/start_time.txt").read())
    d = log_dir(name)
    rows = []
    for r in csv.DictReader(open(f)):
        it = int(r["iteration"])
        ck = glob.glob(f"{d}/model_*{it}.pt")
        ck = [c for c in ck if int(re.search(r"model_(\d+)\.pt", c).group(1)) == it]
        wall = (os.path.getmtime(ck[0]) - t0) if ck else np.nan
        rows.append({**{k: float(v) for k, v in r.items()}, "iteration": it, "wall_min": wall / 60,
                     "transitions": transitions(prefix, it), "run": name, "seed": seed})
    return rows


def load_tb(prefix, seed):
    name = f"{prefix}_s{seed}"
    d = log_dir(name)
    t0 = float(open(f"{RUNS}/{name}/start_time.txt").read())
    ea = EventAccumulator(d, size_guidance={"scalars": 0})
    ea.Reload()
    out = {}
    for tag, _, scale in TB_METRICS:
        if tag in ea.Tags()["scalars"]:
            out[tag] = np.array([((e.wall_time - t0) / 60, e.step, e.value * scale) for e in ea.Scalars(tag)])
    return out


def band(ax, xs_list, ys_list, grid, color, label):
    Y = np.array([np.interp(grid, x, y, left=np.nan, right=np.nan) for x, y in zip(xs_list, ys_list)])
    m = np.nanmean(Y, axis=0)
    ax.plot(grid, m, color=color, lw=2.2, label=label)
    if len(Y) > 1:
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(Y), size=(2000, len(Y)))
        boots = np.nanmean(Y[idx], axis=1)
        ax.fill_between(grid, np.nanpercentile(boots, 2.5, 0), np.nanpercentile(boots, 97.5, 0),
                        color=color, alpha=0.2, lw=0)
    for x, y in zip(xs_list, ys_list):
        ax.plot(x, y, color=color, lw=0.6, alpha=0.3)


def style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def eval_figure(groups, path, xkeys=("wall_min", "transitions")):
    data = {p: [r for s in seeds_of(p) if (r := load_eval(p, s))] for p, _, _ in groups}
    groups = [g for g in groups if data[g[0]]]
    if not groups:
        return
    fig, axes = plt.subplots(len(xkeys), len(EVAL_METRICS), figsize=(5.2 * len(EVAL_METRICS), 4.2 * len(xkeys)),
                             squeeze=False)
    for row, xk in enumerate(xkeys):
        for j, (mk, ml) in enumerate(EVAL_METRICS):
            ax = axes[row, j]
            for p, label, color in groups:
                runs = data[p]
                xs = [np.array([r[xk] for r in run]) / (1e6 if xk == "transitions" else 1) for run in runs]
                ys = [np.array([r[mk] for r in run]) for run in runs]
                hi = max(x.max() for x in xs)
                band(ax, xs, ys, np.linspace(0, hi, 120), color, label)
            style(ax, "Elapsed time including startup (minutes)" if xk == "wall_min"
                  else "Environment transitions (millions)", ml)
            if xk == "wall_min":
                ax.set_xlim(0, 15)
            ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def training_figure(groups, path):
    fig, axes = plt.subplots(1, len(TB_METRICS), figsize=(5.2 * len(TB_METRICS), 4.2))
    for p, label, color in groups:
        runs = [load_tb(p, s) for s in seeds_of(p)]
        if not runs:
            continue
        for ax, (tag, title, _) in zip(axes, TB_METRICS):
            xs = [r[tag][:, 0] for r in runs if tag in r]
            ys = [r[tag][:, 2] for r in runs if tag in r]
            band(ax, xs, ys, np.linspace(0, 15, 150), color, label)
            style(ax, "Elapsed time including startup (minutes)", title)
            ax.set_xlim(0, 15)
            ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    eval_figure(MAIN, f"{out}/main_frozen_eval.png")
    eval_figure(MAIN, f"{out}/main_frozen_eval_wallclock.png", xkeys=("wall_min",))
    training_figure(MAIN, f"{out}/main_training_curves.png")
    eval_figure(SWEEP, f"{out}/sweep_frozen_eval.png", xkeys=("wall_min",))

    summary, all_rows = {}, []
    for p, label, _ in MAIN + SWEEP[1:]:
        seeds = seeds_of(p)
        finals, iters, tb_final = [], [], []
        for s in seeds:
            rows = load_eval(p, s)
            if rows:
                all_rows += rows
                within = [r for r in rows if r["wall_min"] <= 15.0]  # last checkpoint inside the 15 min budget
                finals.append(within[-1] if within else rows[-1])
            tb = load_tb(p, s)
            tag = TB_METRICS[0][0]
            if tag in tb:
                iters.append(int(tb[tag][-1, 1]))
                tb_final.append(float(tb[tag][-1, 2]))
        if not finals:
            continue
        s = {"seeds": seeds, "last_checkpoint_iterations": [int(f["iteration"]) for f in finals],
             "last_logged_iteration": iters, "train_log_lin_reward_final": tb_final}
        for mk, _ in EVAL_METRICS:
            v = np.array([f[mk] for f in finals])
            s[mk] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                     "per_seed": [round(float(x), 4) for x in v]}
        summary[label] = s
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)

    with open(f"{out}/frozen_eval_all.csv", "w", newline="") as f:
        keys = ["run", "seed", "iteration", "transitions", "wall_min", "lin_score", "ang_score",
                "lin_score_trainlog", "ang_score_trainlog", "episode_s", "fall_fraction",
                "planar_vel_rmse", "yaw_rmse", "episode_return", "eval_seed", "num_envs"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            w.writerow(r)

    lines = ["| Setting | Seeds | Last ckpt iter | Lin score | Ang score | Episode (s) | Fall fraction |",
             "|---|---|---|---|---|---|---|"]
    for label, s in summary.items():
        f = lambda k, d=2: f"{s[k]['mean']:.{d}f} ± {s[k]['std']:.{d}f}"
        lines.append(f"| {label} | {len(s['seeds'])} | {min(s['last_checkpoint_iterations'])}-"
                     f"{max(s['last_checkpoint_iterations'])} | {f('lin_score')} | {f('ang_score')} | "
                     f"{f('episode_s', 1)} | {f('fall_fraction')} |")
    open(f"{out}/summary.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
