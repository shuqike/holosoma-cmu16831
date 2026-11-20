"""Headless metric evaluation of a Holosoma FastSAC checkpoint (runs locally in WSL).

Uses Holosoma's own eval_agent loader (same saved training config), replacing only the play loop
with metric logging. Per env, over one 20 s episode (1000 policy steps at 50 Hz):
  fell            = env terminated before the 20 s time-out
  survival_s      = time until first termination (20 if none)
  lin_vel_err     = mean |v_xy(body) - command_xy| (m/s) while alive
  ang_vel_err     = mean |w_z(body) - command_wz| (rad/s) while alive
Usage: python scripts/tvs_eval_metrics.py <out.json> --checkpoint=... [eval_agent args]   (or scripts/tvs_eval_checkpoints.sh)
"""
import json, sys, time
import torch

OUT = sys.argv.pop(1)

from holosoma.agents.fast_sac.fast_sac_agent import FastSACAgent  # noqa: E402
from holosoma.managers.observation.terms.locomotion import get_base_lin_vel, get_base_ang_vel  # noqa: E402
import holosoma.eval_agent as ea  # noqa: E402


def evaluate_policy(self, max_eval_steps=None):
    base = self.env._env
    n, dt = base.num_envs, None
    steps = max_eval_steps or 1000
    obs = self.env.reset()
    alive = torch.ones(n, dtype=torch.bool, device=base.device)
    surv = torch.zeros(n, device=base.device)
    lin_err = torch.zeros(n, device=base.device); ang_err = torch.zeros(n, device=base.device)
    cmd_speed = torch.zeros(n, device=base.device)
    t0 = time.perf_counter()
    with torch.no_grad():
        for k in range(steps):
            cmd = base.command_manager.commands[:, :3].clone()
            nobs = self.obs_normalizer(obs, update=False) if self.obs_normalization else obs
            actions = self.actor(nobs)[0]
            obs, _, dones, _ = self.env.step(actions)
            v = get_base_lin_vel(base)[:, :2]; w = get_base_ang_vel(base)[:, 2]
            a = alive.float()
            lin_err += a * (v - cmd[:, :2]).norm(dim=1)
            ang_err += a * (w - cmd[:, 2]).abs()
            cmd_speed += a * cmd[:, :2].norm(dim=1)
            surv += a
            term = base.reset_buf.bool() & ~base.time_out_buf.bool()
            alive &= ~term
    wall = time.perf_counter() - t0
    dt = base.dt if hasattr(base, "dt") else 0.02
    s = surv.clamp(min=1)
    res = {
        "n_envs": n, "steps": steps, "policy_dt": float(dt), "eval_wall_s": wall,
        "fall_rate": float((~alive).float().mean()),
        "survival_s_mean": float((surv * dt).mean()),
        "lin_vel_err_mps_median": float((lin_err / s).median()),
        "lin_vel_err_mps_mean": float((lin_err / s).mean()),
        "ang_vel_err_radps_median": float((ang_err / s).median()),
        "cmd_speed_mps_mean": float((cmd_speed / s).mean()),
    }
    print("EVAL_RESULT", json.dumps(res), flush=True)
    json.dump(res, open(OUT, "w"), indent=1)


FastSACAgent.evaluate_policy = evaluate_policy
ea.main()
