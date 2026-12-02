"""Export MuJoCo Warp FastSAC/PPO runs to the team's shared results/ CSV schema.

Writes to <out_dir>:
  training_curves.csv        TensorBoard training-log curves (stochastic policy), one row per logged iteration
  training_wall_time.csv     simulator steps at the last logged point within the 900 s budget (incl. startup)
  checkpoint_evaluation.csv  frozen deterministic evaluation of every evaluated checkpoint

Column names and scales match results/fastsac_cma_es (Rozhan) so the folders can be plotted together:
  *_episode_score            = mean over the 20 s episode of exp(-err/sigma) summed per step / 20 s, i.e. 50x the
                               0-1 score (same as scripts/evaluate_g1_checkpoint.py)
  *_tracking_reward          = 0-1 score x reward weight (lin 2.0, yaw 1.5), the training-log scale

Usage: python export_results.py <out_dir>
"""

import csv
import glob
import os
import re
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

HOME = os.path.expanduser("~")
RUNS = f"{HOME}/exp/mj/runs"
EVAL = f"{HOME}/exp/mj/eval"
LOGS = f"{HOME}/holosoma-team/logs/hv-g1-manager"
NUM_ENVS, PPO_STEPS, DT, BUDGET_S = 4096, 24, 0.02, 900.0
SIM = "mujoco_warp"
GROUPS = [("fastsac", "FastSAC"), ("ppo", "PPO"),
          ("fastsac_upd4", "FastSAC (4 updates/step)"), ("fastsac_upd16", "FastSAC (16 updates/step)"),
          ("fastsac_lr1e-4", "FastSAC (lr 1e-4)"), ("fastsac_lr1e-3", "FastSAC (lr 1e-3)")]
CASE = "training conditions (rough terrain, pushes, noise, randomisation)"


def seeds_of(prefix):
    out = []
    for d in glob.glob(f"{RUNS}/{prefix}_s*"):
        m = re.fullmatch(re.escape(prefix) + r"_s(\d+)", os.path.basename(d))
        if m and os.path.exists(f"{d}/end_time.txt"):
            out.append(int(m.group(1)))
    return sorted(out)


def log_dir(name):
    return sorted(glob.glob(f"{LOGS}/*-{name}-locomotion"))[-1]


def steps(prefix, it):
    return it * NUM_ENVS * (PPO_STEPS if prefix.startswith("ppo") else 1)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    curves, walls, evals = [], [], []
    for prefix, method in GROUPS:
        for seed in seeds_of(prefix):
            name = f"{prefix}_s{seed}"
            d = log_dir(name)
            t0 = float(open(f"{RUNS}/{name}/start_time.txt").read())
            ev = glob.glob(f"{d}/events.out.tfevents.*")[0]
            writer_t0 = float(os.path.basename(ev).split(".")[3])
            ea = EventAccumulator(d, size_guidance={"scalars": 0})
            ea.Reload()
            tags = {"Train/mean_reward": "r", "Train/mean_episode_length": "len",
                    "Episode/rew_tracking_lin_vel": "lin", "Episode/rew_tracking_ang_vel": "yaw"}
            by_step = {}
            for tag, k in tags.items():
                for e in ea.Scalars(tag):
                    by_step.setdefault(e.step, {"wall": e.wall_time})[k] = e.value
            last = None
            for it in sorted(by_step):
                v = by_step[it]
                if len(v) < 5:
                    continue
                curves.append([SIM, method, seed, it, steps(prefix, it), round(v["wall"] - writer_t0, 2), v["r"],
                               v["len"], round(v["len"] * DT, 4), v["lin"], v["yaw"]])
                if v["wall"] - t0 <= BUDGET_S:
                    last = it
            walls.append([SIM, method, seed, steps(prefix, last), int(BUDGET_S),
                          "since run start incl. startup and compilation; last logged point"])

            f = f"{EVAL}/{name}/frozen_eval.csv"
            if not os.path.exists(f):
                continue
            rows = []
            for r in csv.DictReader(open(f)):
                it = int(r["iteration"])
                ck = [c for c in glob.glob(f"{d}/model_*.pt") if int(re.search(r"model_(\d+)\.pt", c).group(1)) == it]
                rows.append((it, os.path.getmtime(ck[0]) - t0 if ck else float("nan"), r))
            within = [x for x in rows if x[1] <= BUDGET_S]
            final_it = (within[-1] if within else rows[-1])[0]
            for it, wall, r in rows:
                label = ("15 min controller" if it == final_it else f"checkpoint at {wall / 60:.1f} min")
                lin, ang = float(r["lin_score"]), float(r["ang_score"])
                evals.append([SIM, method, seed, steps(prefix, it), f"{label}; {CASE}", int(float(r["num_envs"])),
                              round(float(r["episode_return"]), 4), round(float(r["episode_s"]), 4),
                              round(float(r["planar_vel_rmse"]), 4), round(float(r["yaw_rmse"]), 4),
                              round(float(r["fall_fraction"]), 4), round(lin / DT, 4), round(ang / DT, 4),
                              round(float(r["lin_score_trainlog"]), 4), round(float(r["ang_score_trainlog"]), 4),
                              it, round(wall, 1), int(float(r["eval_seed"]))])

    def write(fn, header, rows):
        with open(f"{out}/{fn}", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)
        print(fn, len(rows))

    write("training_curves.csv", ["simulator", "method", "training_seed", "iteration", "simulator_steps",
                                  "wall_seconds_since_writer_start", "mean_episode_reward", "mean_episode_steps",
                                  "mean_episode_duration_s", "linear_velocity_tracking_reward",
                                  "yaw_tracking_reward"], curves)
    write("training_wall_time.csv", ["simulator", "method", "training_seed", "simulator_steps", "wall_clock_s",
                                     "timing_scope"], walls)
    write("checkpoint_evaluation.csv", ["simulator", "method", "training_seed", "simulator_steps", "evaluation_case",
                                        "episodes", "mean_episode_return", "mean_episode_duration_s",
                                        "planar_velocity_rmse_mps", "yaw_velocity_rmse_radps", "fall_fraction",
                                        "linear_velocity_episode_score", "angular_velocity_episode_score",
                                        "linear_velocity_tracking_reward", "yaw_tracking_reward",
                                        "checkpoint_iteration", "checkpoint_wall_clock_s", "eval_seed"], evals)


if __name__ == "__main__":
    main()
