"""CMA-ES search in the same Holosoma environment as FastSAC (entry point; the algorithm is holosoma.agents.cma_es).

Loads the FastSAC run's saved config through holosoma.eval_agent (robot, PD gains, terrain, pushes, domain
randomisation, random commands, observation noise), then runs holosoma.agents.cma_es.search.run_search instead of the
evaluation loop. The FastSAC checkpoint only provides that config; its network weights are never used.

Usage: python scripts/tvs_cma_search.py <out_dir> --checkpoint=<fastsac ckpt> [eval_agent args]   (or tvs_cma_search.sh)
Env vars: CMA_POLICY (linear | gait), CMA_HORIZON_S (5), CMA_ENVS_PER_CAND (16), CMA_SIGMA0 (0.02 linear / 0.5 gait),
          CMA_MAX_GENS (1000000), CMA_ADAPTIVE (1), CMA_SNAPSHOT_S (e.g. "900,1800": also keep the state at these marks)
"""
import os
import sys
import time

T_START = time.time()
OUT_DIR = sys.argv.pop(1)

from holosoma.agents.cma_es.search import SearchConfig, run_search  # noqa: E402
from holosoma.agents.fast_sac.fast_sac_agent import FastSACAgent  # noqa: E402
import holosoma.eval_agent as ea  # noqa: E402

env = os.environ.get
CFG = SearchConfig(
    policy=env("CMA_POLICY", "linear"),
    horizon_s=float(env("CMA_HORIZON_S", "5")),
    envs_per_cand=int(env("CMA_ENVS_PER_CAND", "16")),
    sigma0=float(env("CMA_SIGMA0")) if env("CMA_SIGMA0") else None,
    max_gens=int(env("CMA_MAX_GENS", "1000000")),
    adaptive=env("CMA_ADAPTIVE", "1") == "1",
    snapshot_s=tuple(float(s) for s in env("CMA_SNAPSHOT_S", "").split(",") if s),
)


def evaluate_policy(self, max_eval_steps=None):
    run_search(self, OUT_DIR, CFG, T_START)


FastSACAgent.evaluate_policy = evaluate_policy
ea.main()
