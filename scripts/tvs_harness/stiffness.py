"""Paired CPU CMA-ES experiment. Run from the train-vs-search checkout."""
import argparse
import csv
import hashlib
import json
import os
from functools import partial
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
import train_cma
from controllers import ParamGait
from g1env import G1Env, Perturbation, SCENE, rollout

INITIAL = ROOT / "docs/train_vs_search/harness_cma/cma_gait_v3.json"
GAINS = [0.5, 0.75, 1.0, 1.25, 1.5]


def nominal(rng):
    return Perturbation()


def varying_gain(rng):
    return Perturbation(kp_scale=float(rng.uniform(0.75, 1.25)))


def draw(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.8))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.27, top=0.86, wspace=0.24)
    for method, color, style in [("Nominal", "#165993", "o-"), ("Randomized stiffness", "#b84d18", "s--")]:
        subset = [r for r in rows if r["method"] == method]
        for ax, metric in zip(axes, ["fell", "forward_m"]):
            traces = []
            for seed in sorted({r["search_seed"] for r in subset}):
                values = [np.mean([r[metric] for r in subset if r["search_seed"] == seed
                                   and r["kp_scale"] == gain]) for gain in GAINS]
                traces.append(values)
                ax.plot(GAINS, values, color=color, alpha=0.22, lw=1)
            ax.plot(GAINS, np.mean(traces, axis=0), style, color=color, lw=2.2, label=method)
    for ax in axes:
        ax.axvspan(0.75, 1.25, color="grey", alpha=0.1, zorder=0)
        ax.set_xticks(GAINS)
        ax.set_xlabel("Test stiffness multiplier")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
    axes[0].set_ylabel("Fraction of episodes with a fall")
    axes[0].set_ylim(-0.04, 1.04)
    axes[1].set_ylabel("Forward distance before fall or 10 s (m)")
    axes[1].axhline(5, ls=":", color="black", lw=1, label="Commanded distance")
    axes[0].set_title("Falls during the 10-second test", loc="left")
    axes[1].set_title("Distance traveled before stopping", loc="left")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.065, 0.07),
               ncol=3, frameon=False, fontsize=10)
    fig.text(0.08, 0.045, "Thin lines show individual searches. Bold lines show their mean. Shading marks the randomized training range.",
             fontsize=9, color="0.25")
    for ext in ["png", "pdf"]:
        fig.savefig(output / f"stiffness.{ext}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    args = parser.parse_args()
    gens, pop, starts = (1, 4, 1) if args.smoke else (args.generations, 24, 4)
    seeds = [11] if args.smoke else args.seeds
    if len(set(seeds)) != len(seeds) or gens < 1:
        parser.error("Use unique search seeds and positive generations")
    resets = range(700001, 700002 if args.smoke else 700011)
    if not Path(SCENE).is_file():
        parser.error("Set MENAGERIE_DIR to the model checkout containing unitree_g1/scene.xml")
    out = ROOT / "logs/nick_cma" / ("smoke" if args.smoke else f"g{gens}")
    out.mkdir(parents=True, exist_ok=True)
    signature = dict(generations=gens, population=pop, starts=starts, train_seconds=10,
                     sigma=0.15, slip_w=0.5, mujoco=mujoco.__version__,
                     scene=os.path.realpath(SCENE), initial_sha256=hashlib.sha256(INITIAL.read_bytes()).hexdigest())
    model = mujoco.MjModel.from_xml_path(SCENE)
    if model.nu != 29 or any(model.site(name).id < 0 for name in ("left_foot", "right_foot")):
        raise ValueError("Expected the 29-actuator Menagerie G1 with both foot sites")
    build_env = partial(G1Env, model_template=model)
    train_cma.G1Env = build_env
    init = json.loads(INITIAL.read_text())["theta"]
    all_rows = []
    for seed in seeds:
        for label, sampler in [("Nominal", nominal), ("Randomized stiffness", varying_gain)]:
            # Both arms use the same generation-dependent reset schedule in _episode.
            # Only the sampled stiffness changes. The branch's Pool inherits this function on Linux/fork.
            train_cma.sample_perturbation = sampler
            train_cma.CFG.update(seeds=starts, train_s=10.0, slip_w=0.5, drift_w=0, sym_w=0, dr=True)
            path = out / f"{sampler.__name__}_{seed}.json"
            if path.exists():
                result = json.loads(path.read_text())
                if result["protocol"] != signature:
                    raise ValueError(f"Protocol changed for {path}")
            else:
                (score, theta), history = train_cma.cma_es(gens, pop, sigma=0.15, seed=seed, init=init)
                result = dict(protocol=signature, search_seed=seed, method=label,
                              score=score, theta=theta.tolist(), history=history)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(result))
                tmp.replace(path)
            for gain in GAINS:
                for reset in resets:
                    env = build_env(Perturbation(kp_scale=gain), v_cmd=0.5, episode_s=10, seed=reset)
                    metrics = rollout(env, ParamGait(result["theta"]))
                    all_rows.append(dict(method=label, search_seed=seed, reset=reset, kp_scale=gain,
                                         **{k: metrics[k] for k in ["fell", "forward_m", "speed_err"]}))
    if len(seeds) == 1 and not args.smoke:
        out = out / f"seed_{seeds[0]}"
        out.mkdir(exist_ok=True)
    with (out / "episodes.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    draw(all_rows, out)
    print(out)


if __name__ == "__main__":
    import multiprocessing as mp
    mp.set_start_method("fork")
    main()
