"""CMA-ES search inside Holosoma's G1 velocity-tracking environment (the "search" arm next to FastSAC).

Runs in the environment of a loaded Holosoma experiment (scripts/tvs_cma_search.py loads the FastSAC run's saved config
through holosoma.eval_agent, so robot, PD gains, terrain, pushes, domain randomisation, random velocity commands and
observation noise are the same as in FastSAC training; the FastSAC network weights are never used).

Design choices (not taken from the literature):
  * policy: `linear` (tanh(W @ normalise(obs) + b) * B on FastSAC's 100-dim actor observation, 2,929 parameters) or
    `gait` (24-parameter structured gait with balance feedback); see policies.py
  * fitness: Holosoma's own per-step reward, summed over the rollout while the robot has not fallen, averaged over the
    envs assigned to the candidate
  * optimiser: sep-CMA-ES (sep_cma.py), start at all-zero parameters (= hold Holosoma's default pose)
  * population: num_envs / envs_per_cand candidates; every generation all envs are reset
  * rollout length: adaptive, 2x the best candidate's survival in the previous generation, clamped to [2, 10] s in 0.5 s
    steps (adaptive=False uses horizon_s). Fitness only uses ranks within a generation.
  * linear policy only: running observation normalisation (ARS V2 style), identity in generation 0
Each generation writes cma_state.json (mean, best-so-far, observation statistics) and cma_log.json to out_dir, so a
wall-clock `timeout` leaves usable results.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass

import torch

from holosoma.agents.cma_es.policies import make_policy
from holosoma.agents.cma_es.sep_cma import RunningNorm, SepCMA

H_MIN, H_MAX = 2.0, 10.0


@dataclass
class SearchConfig:
    policy: str = "linear"  # linear | gait
    horizon_s: float = 5.0  # used only when adaptive is False
    envs_per_cand: int = 16
    sigma0: float | None = None  # default: 0.02 (linear), 0.5 (gait)
    max_gens: int = 1_000_000
    adaptive: bool = True
    # wall-clock marks (s since process start): the first state saved after each mark is also kept as
    # cma_state_<mark>s.json, so one long run gives results for several budgets
    snapshot_s: tuple = ()

    def __post_init__(self):
        if self.sigma0 is None:
            self.sigma0 = 0.02 if self.policy == "linear" else 0.5


def run_search(agent, out_dir: str, cfg: SearchConfig, t_start: float) -> None:
    """Run the search on a loaded FastSACAgent's environment (agent.env); agent.actor is not used."""
    os.makedirs(out_dir, exist_ok=True)
    base = agent.env._env
    dev, n_envs = base.device, base.num_envs
    bound = agent.env._action_boundaries.to(dev).float()
    obs = agent.env.reset()
    n_obs, n_act = obs.shape[1], bound.shape[0]
    pol = make_policy(cfg.policy, base, n_obs, bound)
    epc = cfg.envs_per_cand
    lam = n_envs // epc
    cand = torch.arange(lam * epc, device=dev) // epc  # env -> candidate (extra envs, if any, unused)
    horizon = H_MIN if cfg.adaptive else cfg.horizon_s
    steps = int(round(horizon / base.dt))
    es = SepCMA(pol.n_par, lam, cfg.sigma0, dev)
    norm = RunningNorm(n_obs, dev)
    best = {"fitness": -1e30}
    log = []
    env_steps = 0
    t_setup = time.time() - t_start
    pending = sorted(float(s) for s in cfg.snapshot_s)
    print(
        f"CMA_SETUP {json.dumps(asdict(cfg))} params={pol.n_par} lam={lam} startup_s={t_setup:.1f} "
        f"obs={n_obs} act={n_act}",
        flush=True,
    )
    with torch.no_grad():
        while es.gen < cfg.max_gens:
            tg = time.time()
            X = es.ask()  # [lam, n_par]
            P = X[cand]  # [lam * epc, n_par]
            if norm.n == 0 or not pol.uses_norm:
                mean, std = torch.zeros(n_obs, device=dev), torch.ones(n_obs, device=dev)
            else:
                mean, std = norm.mean.clone(), norm.std()  # frozen within a generation
            obs = agent.env.reset()
            m = lam * epc
            alive = torch.ones(m, dtype=torch.bool, device=dev)
            ret = torch.zeros(m, device=dev)
            surv = torch.zeros(m, device=dev)
            seen = []
            for k in range(steps):
                a = torch.zeros(n_envs, n_act, device=dev)
                a[:m] = pol.act(P, obs[:m], base, mean, std)
                obs, rew, _, _ = agent.env.step(a)
                af = alive.float()
                ret += af * rew[:m]
                surv += af
                alive &= ~(base.reset_buf[:m].bool() & ~base.time_out_buf[:m].bool())
                if k % 10 == 0:
                    seen.append(obs[:m][alive])
            norm.update(torch.cat(seen))
            fit = ret.view(lam, epc).mean(1)
            s_c = surv.view(lam, epc).mean(1) * base.dt
            fall_c = (~alive).view(lam, epc).float().mean(1)
            es.tell(fit)
            gb = int(torch.argmax(fit))
            if float(fit[gb]) > best["fitness"]:
                best = {"fitness": float(fit[gb]), "gen": es.gen - 1, "params": X[gb].tolist()}
            env_steps += steps * n_envs
            rec = {
                "gen": es.gen - 1, "horizon_s": horizon, "wall_s": time.time() - t_start, "gen_s": time.time() - tg,
                "fit_best": float(fit[gb]), "fit_median": float(fit.median()), "fit_mean": float(fit.mean()),
                "best_so_far": best["fitness"], "sigma": es.sigma,
                "surv_s_median": float(s_c.median()), "surv_s_best_cand": float(s_c[gb]),
                "fall_rate_median": float(fall_c.median()), "env_steps": int(env_steps),
            }
            log.append(rec)
            print("CMA_GEN " + json.dumps(rec), flush=True)
            if cfg.adaptive:
                horizon = min(H_MAX, max(H_MIN, math.ceil(2 * float(s_c[gb]) * 2) / 2))
                steps = int(round(horizon / base.dt))
            state = {
                "policy": cfg.policy, "config": asdict(cfg), "wall_s": rec["wall_s"], "n_obs": n_obs, "n_act": n_act,
                "envs_per_cand": epc, "lam": lam, "sigma0": cfg.sigma0, "startup_s": t_setup, "gen": es.gen,
                "sigma": es.sigma, "mean_params": es.m.tolist(), "best": best,
                "obs_mean": norm.mean.tolist(), "obs_std": norm.std().tolist(), "action_bound": bound.tolist(),
            }
            tmp = os.path.join(out_dir, "cma_state.json.tmp")
            with open(tmp, "w") as f:
                json.dump(state, f)
            os.replace(tmp, os.path.join(out_dir, "cma_state.json"))
            while pending and rec["wall_s"] >= pending[0]:
                with open(os.path.join(out_dir, f"cma_state_{int(pending.pop(0))}s.json"), "w") as f:
                    json.dump(state, f)
            with open(os.path.join(out_dir, "cma_log.json"), "w") as f:
                json.dump(log, f)
