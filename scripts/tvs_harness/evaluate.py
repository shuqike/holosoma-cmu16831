"""Nominal evaluation + one-at-a-time simulator sensitivity sweep (RQ2) for all available controllers.

Writes eval_runs.csv, summary_nominal.csv and figures/ in docs/train_vs_search/harness_cma/ (or $TVS_DATA/harness_cma).
"""
import csv
import json
import os
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from controllers import ParamGait, PDStand, RandomOffsets
from g1env import G1Env, Perturbation, rollout

ROOT = os.path.join(os.environ.get("TVS_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs", "train_vs_search"), "harness_cma")
FIG = os.path.join(ROOT, "figures")
SEEDS = range(100, 105)          # held-out reset seeds (training used 0-2)
NOMINAL_SEEDS = range(100, 110)
EPISODE_S = 10.0
V_CMD = 0.5

# One parameter changed at a time; nominal value is in each list. Ranges are design choices
# spanning roughly 0.5x-2x of the Menagerie defaults (no literature-derived range yet).
SWEEP = {
    "friction_scale":    [0.4, 0.6, 0.8, 1.0, 1.5],
    "timestep":          [0.001, 0.002, 0.004, 0.005],
    "contact_timeconst": [0.005, 0.01, 0.02, 0.04],
    "kp_scale":          [0.5, 0.75, 1.0, 1.5],
    "action_delay":      [0, 1, 2, 3],
    "torso_payload":     [0.0, 3.0, 6.0, 10.0],
}


def make_controllers():
    ctrls = {"pd_stand": lambda: PDStand(), "random": lambda: RandomOffsets(seed=0)}
    for name, fn in (("cma_gait", "cma_gait.json"), ("cma_gait_v2", "cma_gait_v2.json"), ("cma_gait_v3", "cma_gait_v3.json"), ("cma_gait_v4_dr", "cma_gait_v4_dr.json"), ("cma_gait_v5", "cma_gait_v5.json")):
        p = os.path.join(ROOT, fn)
        if os.path.exists(p):
            theta = json.load(open(p))["theta"]
            ctrls[name] = (lambda th: (lambda: ParamGait(th)))(theta)
    return ctrls


def run_one(job):
    cname, param, value, seed = job
    pert = Perturbation(**({param: value} if param else {}))
    env = G1Env(pert, v_cmd=V_CMD, episode_s=EPISODE_S, seed=seed)
    r = rollout(env, make_controllers()[cname]())
    return {"controller": cname, "param": param or "nominal", "value": value, "seed": seed, **r}


def main():
    os.makedirs(FIG, exist_ok=True)
    ctrls = make_controllers()
    jobs = [(c, None, None, s) for c in ctrls for s in NOMINAL_SEEDS]
    jobs += [(c, k, v, s) for c in ctrls if c != "random" for k, vals in SWEEP.items() for v in vals for s in SEEDS]
    with Pool(os.cpu_count()) as pool:
        rows = pool.map(run_one, jobs)
    keys = list(rows[0].keys())
    with open(os.path.join(ROOT, "eval_runs.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, keys); wr.writeheader(); wr.writerows(rows)

    # ---- nominal summary (fell = fraction of episodes; other metrics = median over 10 held-out seeds)
    metrics = ["fell", "survival_s", "forward_m", "mean_vx", "speed_err", "lateral_drift_m", "cost_of_transport",
               "foot_slip_mps", "step_time_s", "step_time_cv", "step_symmetry_index", "double_support_frac",
               "wall_s", "controller_s_per_step"]
    with open(os.path.join(ROOT, "summary_nominal.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["controller", "n"] + metrics)
        for c in ctrls:
            R = [r for r in rows if r["controller"] == c and r["param"] == "nominal"]
            wr.writerow([c, len(R)] + [f"{(np.mean if m == 'fell' else np.nanmedian)([float(r[m]) for r in R]):.4g}" for m in metrics])
    print(open(os.path.join(ROOT, "summary_nominal.csv")).read())

    # ---- sensitivity figure: survival and forward speed per perturbation
    cs = [c for c in ctrls if c != "random"]
    colors = {"pd_stand": "#4C78A8", "cma_gait": "#E45756", "cma_gait_v2": "#54A24B", "cma_gait_v3": "#B279A2", "cma_gait_v4_dr": "#F58518", "cma_gait_v5": "#72B7B2"}
    fig, axes = plt.subplots(2, len(SWEEP), figsize=(3.0 * len(SWEEP), 5.6), sharey="row")
    for j, (k, vals) in enumerate(SWEEP.items()):
        for c in cs:
            surv, vx = [], []
            for v in vals:
                R = [r for r in rows if r["controller"] == c and r["param"] == k and r["value"] == v]
                surv.append(np.mean([r["survival_s"] for r in R])); vx.append(np.mean([r["mean_vx"] for r in R]))
            x = np.arange(len(vals))
            axes[0, j].plot(x, surv, "o-", color=colors[c], label=c)
            axes[1, j].plot(x, vx, "o-", color=colors[c], label=c)
        for i in range(2):
            axes[i, j].set_xticks(np.arange(len(vals))); axes[i, j].set_xticklabels([str(v) for v in vals], fontsize=8)
            axes[i, j].grid(alpha=0.3)
        axes[1, j].set_xlabel(k)
        nominal = vals.index(getattr(Perturbation(), k))
        for i in range(2):
            axes[i, j].axvline(nominal, color="grey", ls=":", lw=1)
    axes[0, 0].set_ylabel("survival (s, of 10)")
    axes[1, 0].set_ylabel("mean forward speed (m/s)")
    axes[1, 0].axhline(V_CMD, color="grey", lw=0.8)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Simulator sensitivity (one setting changed at a time, mean of 5 held-out seeds; dotted = nominal)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "sensitivity.png"), dpi=130)

    # ---- CMA-ES compute curve
    runs = [(n, f) for n, f in (("cma_gait", "cma_gait.json"), ("cma_gait_v2", "cma_gait_v2.json"), ("cma_gait_v3", "cma_gait_v3.json"), ("cma_gait_v4_dr", "cma_gait_v4_dr.json"), ("cma_gait_v5", "cma_gait_v5.json"))
            if os.path.exists(os.path.join(ROOT, f))]
    if runs:
        # training fitness differs between runs (episode length, slip penalty), so normalise by the
        # standing-still score (0.5 per s) and the maximum (1.5 per s): 0 = standing, 1 = perfect tracking.
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        for n, f in runs:
            J = json.load(open(os.path.join(ROOT, f)))
            T = J.get("config", {}).get("train_s", 6.0)
            norm = lambda v: (v - 0.5 * T) / (1.0 * T)
            log = J["log"]
            steps = np.array([e["physics_steps"] for e in log]) / 1e6
            wall = np.array([e["wall_s"] for e in log]) / 60
            for a, xx in ((ax[0], steps), (ax[1], wall)):
                a.plot(xx, [norm(e["best_so_far"]) for e in log], color=colors[n], label=f"{n} best so far")
                a.plot(xx, [norm(e["gen_median"]) for e in log], color=colors[n], alpha=0.35, lw=1, label=f"{n} gen median")
        for a, xl in ((ax[0], "physics steps (millions)"), (ax[1], "wall-clock (min, 24 CPU workers)")):
            a.axhline(0, color="#4C78A8", ls="--", lw=1); a.set_xlabel(xl); a.grid(alpha=0.3)
        ax[0].set_ylabel("training fitness (0 = standing, 1 = max)"); ax[0].legend(fontsize=7)
        fig.suptitle("CMA-ES on a 15-parameter gait: fitness vs compute")
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "cma_compute_curve.png"), dpi=130)


if __name__ == "__main__":
    main()
