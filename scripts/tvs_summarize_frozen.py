"""Collect frozen-evaluation results (tvs_frozen_eval.sh) into docs/train_vs_search/frozen_eval/ as a CSV and a table.

Usage: python scripts/tvs_summarize_frozen.py [<$TVS_RUNS/frozen to copy evaluation.json files from>]
"""
import glob
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("TVS_DATA") or os.path.join(HERE, "..", "docs", "train_vs_search")
D = os.path.join(DATA, "frozen_eval")
os.makedirs(D, exist_ok=True)
if len(sys.argv) > 1:
    for f in glob.glob(os.path.join(sys.argv[1], "*", "evaluation.json")):
        shutil.copy(f, os.path.join(D, os.path.basename(os.path.dirname(f)) + ".json"))

KEYS = ["episode_seconds", "episode_return", "discounted_episode_return", "linear_velocity_episode_score",
        "angular_velocity_episode_score", "episode_planar_velocity_rmse_mps", "episode_yaw_velocity_rmse_radps",
        "action_rate_episode_penalty"]
rows = []
for f in sorted(glob.glob(os.path.join(D, "*.json"))):
    r = json.load(open(f))
    rows.append((os.path.basename(f)[:-5], r))

with open(os.path.join(D, "frozen_eval_summary.csv"), "w") as f:
    f.write("name,algorithm,training_transitions,num_envs,seed,fall_fraction,"
            + ",".join(f"{k}_mean,{k}_se" for k in KEYS) + "\n")
    for name, r in rows:
        f.write(f"{name},{r['algorithm']},{r.get('training_transitions', '')},{r['num_envs']},{r['seed']},"
                f"{r['fall_fraction']:.4f}," + ",".join(f"{r[k]['mean']:.4g},{r[k]['standard_error']:.2g}" for k in KEYS)
                + "\n")

md = ["| policy | falls | episode length (s) | return | lin-vel score | planar vel RMSE (m/s) | yaw RMSE (rad/s) |",
      "|---|---|---|---|---|---|---|"]
for name, r in rows:
    pm = lambda k, d=2: f"{r[k]['mean']:.{d}f} ± {r[k]['standard_error']:.{d}f}"  # noqa: E731
    md.append(f"| {name} | {100 * r['fall_fraction']:.1f} % | {pm('episode_seconds', 1)} | {pm('episode_return', 1)} | "
              f"{pm('linear_velocity_episode_score')} | {pm('episode_planar_velocity_rmse_mps')} | "
              f"{pm('episode_yaw_velocity_rmse_radps')} |")
open(os.path.join(D, "frozen_eval_table.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
