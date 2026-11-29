"""Black-box baseline: CMA-ES over the 15-parameter gait (controllers.ParamGait), CPU MuJoCo.

Logs best fitness vs. cumulative physics steps and wall-clock, for the RQ1 compute curves.
Usage: MENAGERIE_DIR=... python scripts/tvs_harness/train_cma.py [generations] [popsize] [--seeds N --train_s S --slip_w W --init f.json --sigma s --dr --drift_w w --sym_w w --out file.json]
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from controllers import N_GAIT, ParamGait
from g1env import CONTROL_DT, G1Env, Perturbation, rollout

OUT = os.path.join(os.environ.get("TVS_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs", "train_vs_search"), "harness_cma")
V_CMD = 0.5
# Defaults = v1 (1 seed, 6 s, no slip penalty); later runs set options on the command line.
CFG = {"seeds": 1, "train_s": 6.0, "slip_w": 0.0, "out": "cma_gait.json", "dr": False, "drift_w": 0.0, "sym_w": 0.0}

# Domain-randomisation ranges (design choice, not from the literature): roughly the inner half of the evaluate.py sweep, so the
# sweep's extreme values (friction 0.4/1.5, kp 0.5/1.5, contact 0.005/0.04, dt 5 ms, delay 2-3, payload 6-10 kg)
# stay out of the training distribution.
DR_RANGES = {
    "friction_scale": ("uniform", 0.6, 1.2),
    "timestep": ("choice", [0.002, 0.0025, 0.004]),
    "contact_timeconst": ("uniform", 0.01, 0.03),
    "kp_scale": ("uniform", 0.75, 1.25),
    "action_delay": ("choice", [0, 1]),
    "torso_payload": ("uniform", 0.0, 3.0),
}


def sample_perturbation(rng):
    kw = {}
    for k, spec in DR_RANGES.items():
        kw[k] = float(rng.uniform(spec[1], spec[2])) if spec[0] == "uniform" else spec[1][rng.integers(len(spec[1]))]
    kw["action_delay"] = int(kw["action_delay"])
    return Perturbation(**kw)


def _episode(theta, seed, gen=0):
    pert = None
    if CFG["dr"]:
        # same random simulators for every candidate within a generation (common random numbers), new ones each generation
        pert = sample_perturbation(np.random.default_rng([gen, seed]))
    env = G1Env(pert, v_cmd=V_CMD, episode_s=CFG["train_s"], seed=seed + 1000 * gen * CFG["dr"])
    r = rollout(env, ParamGait(theta))
    vx, vy = np.array(env.ep.vx), np.array(env.ep.vy)
    track = np.clip(1 - np.abs(vx - V_CMD) / V_CMD, -1, 1)
    C = np.array(env.ep.contact, float)
    slip = (C * np.array(env.ep.foot_speed)).sum(1)          # m/s of stance-foot sliding this step
    y = np.array(env.ep.xy)[:, 1]
    drift = np.abs(y - y[0])                                    # m of sideways displacement from the start line
    f = float(np.sum(0.5 + track - 0.5 * np.abs(vy) - CFG["slip_w"] * slip - CFG["drift_w"] * drift) * CONTROL_DT)
    if CFG["sym_w"]:
        si = r["step_symmetry_index"]
        si = 1.0 if not np.isfinite(si) else min(si, 1.0)      # no detectable alternating steps = worst case
        f -= CFG["sym_w"] * si * r["survival_s"]
    return f, env.physics_steps, r


def _init_worker(cfg):
    CFG.update(cfg)   # Windows spawns fresh interpreters: copy the run settings into each worker


def fitness(job):
    theta, gen = job
    """Per control step: 0.5 alive bonus + speed tracking in [-1, 1] - 0.5 |lateral vel| - slip_w * stance-foot
    sliding speed - drift_w * sideways displacement (m); summed over the episode, minus sym_w * step symmetry index
    per second survived; and averaged over CFG['seeds'] reset seeds."""
    outs = [_episode(theta, s, gen) for s in range(CFG["seeds"])]
    return float(np.mean([o[0] for o in outs])), sum(o[1] for o in outs), outs[0][2]


def cma_es(gens=40, lam=24, sigma=0.3, seed=0, init=None, on_generation=None):
    """Plain (mu/mu_w, lambda)-CMA-ES (Hansen 2016 tutorial defaults)."""
    rng = np.random.default_rng(seed)
    n = N_GAIT
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); w /= w.sum()
    mueff = 1 / np.sum(w ** 2)
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))
    mean, C = (np.zeros(n) if init is None else np.array(init, float)), np.eye(n)
    pc, ps = np.zeros(n), np.zeros(n)
    log, best = [], (-np.inf, None)
    steps_total, t0 = 0, time.perf_counter()
    with Pool(min(lam, os.cpu_count() or 4), initializer=_init_worker, initargs=(dict(CFG),)) as pool:
        for g in range(gens):
            evals, B = np.linalg.eigh(C)
            D = np.sqrt(np.maximum(evals, 1e-20))
            z = rng.standard_normal((lam, n))
            y = z @ np.diag(D) @ B.T
            X = mean + sigma * y
            res = pool.map(fitness, [(x, g) for x in X])
            F = np.array([r[0] for r in res])
            steps_total += sum(r[1] for r in res)
            order = np.argsort(-F)
            if F[order[0]] > best[0]:
                best = (float(F[order[0]]), X[order[0]].copy())
            yw = w @ y[order[:mu]]
            mean = mean + sigma * yw
            Cinvsqrt = B @ np.diag(1 / D) @ B.T
            ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * Cinvsqrt @ yw
            hsig = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * (g + 1))) / chiN < 1.4 + 2 / (n + 1)
            pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * yw
            yk = y[order[:mu]]
            C = ((1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
                 + cmu * (yk.T * w) @ yk)
            sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1))
            entry = {"gen": g, "best_so_far": best[0], "gen_best": float(F[order[0]]),
                     "gen_median": float(np.median(F)), "sigma": float(sigma),
                     "physics_steps": int(steps_total), "wall_s": time.perf_counter() - t0,
                     "gen_best_forward_m": res[order[0]][2]["forward_m"], "gen_best_fell": res[order[0]][2]["fell"]}
            log.append(entry)
            if on_generation is not None:
                on_generation(g + 1, best, entry)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in entry.items()}), flush=True)
    return best, log


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("gens", type=int, nargs="?", default=40)
    ap.add_argument("lam", type=int, nargs="?", default=24)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--train_s", type=float, default=6.0)
    ap.add_argument("--slip_w", type=float, default=0.0)
    ap.add_argument("--out", default="cma_gait.json")
    ap.add_argument("--init", default=None, help="warm-start from the theta in this results json")
    ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--drift_w", type=float, default=0.0)
    ap.add_argument("--sym_w", type=float, default=0.0)
    ap.add_argument("--dr", action="store_true", help="randomise simulator settings each episode (DR_RANGES)")
    a = ap.parse_args()
    CFG.update(seeds=a.seeds, train_s=a.train_s, slip_w=a.slip_w, out=a.out, dr=a.dr, drift_w=a.drift_w, sym_w=a.sym_w)
    gens, lam = a.gens, a.lam
    os.makedirs(OUT, exist_ok=True)
    init = json.load(open(os.path.join(OUT, a.init)))["theta"] if a.init else None
    CFG["init"], CFG["sigma"] = a.init, a.sigma
    (fbest, theta), log = cma_es(gens, lam, sigma=a.sigma, init=init)
    json.dump({"fitness": fbest, "theta": theta.tolist(), "v_cmd": V_CMD, "config": CFG,
               "generations": gens, "popsize": lam, "log": log},
              open(os.path.join(OUT, CFG["out"]), "w"), indent=1)
    print("best fitness", fbest)
