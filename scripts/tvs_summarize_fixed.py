"""Collect fixed-command eval JSONs into docs/train_vs_search/fastsac/eval_fixed/ (CSV + markdown table).

Usage: python scripts/tvs_summarize_fixed.py <dir with model_*_{train,flat}.json>"""
import glob
import json
import os
import shutil
import sys

SRC = sys.argv[1]
DATA = os.environ.get("TVS_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "train_vs_search")
D = os.path.join(DATA, "fastsac", "eval_fixed")
os.makedirs(D, exist_ok=True)
COND = {"train": "mixed terrain + pushes", "flat": "flat, no pushes"}

rows = []
for f in sorted(glob.glob(os.path.join(SRC, "model_*.json"))):
    if not os.path.samefile(os.path.dirname(os.path.abspath(f)), D):
        shutil.copy(f, D)
    it, cond = os.path.basename(f)[6:-5].split("_")
    for name, g in json.load(open(f))["groups"].items():
        rows.append((int(it), cond, name, g))

keys = ["fall_rate", "survival_s_mean", "lin_vel_err_mps_median", "yaw_err_radps_median", "vx_mean", "vy_mean", "wz_mean"]
with open(os.path.join(D, "fixed_command_summary.csv"), "w") as f:
    f.write("iteration,condition,command,cmd_vx,cmd_vy,cmd_wz,n," + ",".join(keys) + "\n")
    for it, cond, name, g in rows:
        f.write(f"{it},{cond},{name}," + ",".join(str(c) for c in g["command"]) + f",{g['n']},"
                + ",".join(f"{g[k]:.4g}" for k in keys) + "\n")

md = []
for it in sorted({r[0] for r in rows}, reverse=True):
    for cond in ("train", "flat"):
        sel = [r for r in rows if r[0] == it and r[1] == cond]
        if not sel:
            continue
        md.append(f"\n**Checkpoint {it // 1000}k, {COND[cond]}** (128 episodes per command)\n")
        md.append("| command (vx, vy, wz) | falls | lin-vel error (m/s) | yaw error (rad/s) | achieved vx, vy (m/s), wz (rad/s) |")
        md.append("|---|---|---|---|---|")
        for _, _, name, g in sel:
            c = g["command"]
            md.append(f"| {name} ({c[0]:g}, {c[1]:g}, {c[2]:g}) | {100 * g['fall_rate']:.1f} % | "
                      f"{g['lin_vel_err_mps_median']:.2f} | {g['yaw_err_radps_median']:.2f} | "
                      f"{g['vx_mean']:.2f}, {g['vy_mean']:.2f}, {g['wz_mean']:.2f} |")
open(os.path.join(D, "fixed_command_tables.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
