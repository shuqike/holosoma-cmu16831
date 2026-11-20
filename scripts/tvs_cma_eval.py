"""Evaluate a CMA-ES policy (tvs_cma_search.py output, linear or gait) with the same scripts as FastSAC.

Swaps the loaded FastSAC actor for the searched policy (CMA-ES mean, or best-so-far; plus observation statistics for the
linear policy), then runs the random-command evaluation (tvs_eval_metrics.py) or the fixed-command evaluation
(tvs_fixed_cmd_eval.py)
unchanged. The FastSAC checkpoint passed with --checkpoint only provides the env config.

Usage: python scripts/tvs_cma_eval.py <random|fixed> <cma_state.json> <mean|best> <out.json> --checkpoint=... [eval_agent args]
"""
import json
import os
import runpy
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MODE, STATE, WHICH = sys.argv.pop(1), sys.argv.pop(1), sys.argv.pop(1)
st = json.load(open(STATE))
PARAMS = st["mean_params"] if WHICH == "mean" else st["best"]["params"]

from holosoma.agents.fast_sac.fast_sac_agent import FastSACAgent  # noqa: E402


class LinearActor(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        na, nx = st["n_act"], st["n_obs"]
        p = torch.tensor(PARAMS, device=device)
        self.W, self.b = p[: na * nx].view(na, nx), p[na * nx:]
        self.mean = torch.tensor(st["obs_mean"], device=device)
        self.std = torch.tensor(st["obs_std"], device=device)
        self.bound = torch.tensor(st["action_bound"], device=device)

    def forward(self, obs):
        x = ((obs - self.mean) / self.std).clamp(-5, 5)
        return (torch.tanh(x @ self.W.T + self.b) * self.bound,)


class GaitActor(torch.nn.Module):
    """Structured gait policy (holosoma.agents.cma_es.policies.GaitPolicy) with the searched parameters, same for every env."""

    def __init__(self, base):
        super().__init__()
        from holosoma.agents.cma_es.policies import GaitPolicy
        self.base = base
        self.pol = GaitPolicy(base, torch.tensor(st["action_bound"], device=base.device))
        self.p = torch.tensor(PARAMS, device=base.device)

    def forward(self, obs):
        return (self.pol.act(self.p.expand(obs.shape[0], -1), obs, self.base),)


def wrap(orig):
    def evaluate_policy(self, max_eval_steps=None):
        base = self.env._env
        self.actor = GaitActor(base) if st.get("policy", "linear") == "gait" else LinearActor(base.device)
        self.obs_normalization = False
        print(f"LIN_EVAL using CMA-ES {WHICH} params from {STATE} (gen {st['gen']})", flush=True)
        return orig(self, max_eval_steps)
    return evaluate_policy


if MODE == "fixed":
    import tvs_fixed_cmd_eval as fce
    fce.CONTROLLER = f"cma_{st.get('policy', 'linear')}_{WHICH}"

    def main():
        fce.OUT = sys.argv.pop(1)
        from holosoma.managers.command.terms.locomotion import LocomotionCommand
        LocomotionCommand._resample = fce._resample
        FastSACAgent.evaluate_policy = wrap(fce.evaluate_policy)
        fce.ea.main()
    main()
else:
    # tvs_eval_metrics.py sets FastSACAgent.evaluate_policy at import time and then calls ea.main(); wrap it in between.
    import holosoma.eval_agent as ea
    real_main = ea.main

    def patched_main():
        FastSACAgent.evaluate_policy = wrap(FastSACAgent.evaluate_policy)
        real_main()
    ea.main = patched_main
    runpy.run_path(os.path.join(HERE, "tvs_eval_metrics.py"), run_name="__main__")
