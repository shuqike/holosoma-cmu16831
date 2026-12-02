"""Frozen (deterministic) first-episode evaluation of Holosoma G1 checkpoints on MuJoCo Warp.

Port of the team's evaluate_g1_checkpoint.py (experiment/supermimic branch) to the current
Holosoma / mujoco-fix code base, for FastSAC and PPO, evaluating every checkpoint of a run.

Protocol (same as the team script):
  * the training task is used unchanged (terrain, commands, observation noise, domain
    randomization and pushes all enabled); only num_envs, seed and headless change
  * deterministic actions: the policy mean (algo.get_inference_policy()), no exploration noise
  * fresh environment state for every checkpoint: the training curriculum is NOT loaded;
    the env's initial curriculum state is captured once and restored before each checkpoint
  * evaluation seed is fixed (default 31415) and reported; resets are seeded with seed+1
  * each env runs exactly its first episode (max 20 s); metrics are averaged over envs

Usage:
  python frozen_eval.py --run-dir <holosoma log dir> --out <dir> [--num-envs 512] [--seed 31415]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import time
from dataclasses import replace
from pathlib import Path

METRIC_KEYS = ("linear_score", "angular_score", "linear_squared_error", "yaw_squared_error", "action_rate")


def checkpoint_iteration(path: Path) -> int:
    return int(re.search(r"model_(\d+)\.pt$", path.name).group(1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--seed", type=int, default=31415)
    ap.add_argument("--max-checkpoints", type=int, default=0, help="debug: evaluate only the first N")
    ap.add_argument("--every", type=int, default=0, help="only checkpoints whose iteration is a multiple of this")
    args = ap.parse_args()

    ckpts = sorted(args.run_dir.glob("model_*.pt"), key=checkpoint_iteration)
    if args.every:
        ckpts = [c for c in ckpts if checkpoint_iteration(c) % args.every == 0]
    if args.max_checkpoints:
        ckpts = ckpts[: args.max_checkpoints]
    assert ckpts, f"no checkpoints in {args.run_dir}"
    args.out.mkdir(parents=True, exist_ok=True)

    from holosoma.utils.common import seeding
    from holosoma.utils.eval_utils import CheckpointConfig, load_saved_experiment_config
    from holosoma.utils.helpers import get_class
    from holosoma.utils.safe_torch_import import torch
    from holosoma.utils.sim_utils import setup_simulation_environment
    from holosoma.managers.observation.terms.locomotion import get_base_ang_vel, get_base_lin_vel
    from holosoma.managers.reward.terms.locomotion import tracking_ang_vel, tracking_lin_vel

    saved_cfg, _ = load_saved_experiment_config(CheckpointConfig(checkpoint=str(ckpts[0])))
    cfg = replace(
        saved_cfg,
        training=replace(saved_cfg.training, num_envs=args.num_envs, seed=args.seed, headless=True),
        logger=replace(saved_cfg.logger, base_dir=str(args.out / "_holosoma_logs")),
    )
    task_keys = ("simulator", "robot", "terrain", "observation", "action", "command", "reward",
                 "termination", "randomization", "curriculum")
    task_sha = hashlib.sha256(
        json.dumps({k: repr(getattr(cfg, k, None)) for k in task_keys}, sort_keys=True).encode()
    ).hexdigest()

    seeding(args.seed, torch_deterministic=False)
    env, device, _ = setup_simulation_environment(cfg)
    algo = get_class(cfg.algo._target_)(
        device=device, env=env, config=cfg.algo.config, log_dir=str(args.out / "_holosoma_logs"),
        multi_gpu_cfg=None,
    )
    algo.setup()
    initial_env_state = algo._collect_env_state()  # fresh curriculum, restored before every checkpoint

    metrics: dict = {}
    compute_reward = env._compute_reward
    lin_params = env.reward_manager.get_term_cfg("tracking_lin_vel").params
    ang_params = env.reward_manager.get_term_cfg("tracking_ang_vel").params
    lin_weight = env.reward_manager.get_term_cfg("tracking_lin_vel").weight
    ang_weight = env.reward_manager.get_term_cfg("tracking_ang_vel").weight

    def record_reward():
        compute_reward()
        metrics["linear_score"] = tracking_lin_vel(env, **lin_params).clone()
        metrics["angular_score"] = tracking_ang_vel(env, **ang_params).clone()
        cmd = env.command_manager.commands
        metrics["linear_squared_error"] = (cmd[:, :2] - get_base_lin_vel(env)[:, :2]).square().sum(-1)
        metrics["yaw_squared_error"] = (cmd[:, 2] - get_base_ang_vel(env)[:, 2]).square()
        metrics["action_rate"] = (env.action_manager.action - env.action_manager.prev_action).square().sum(-1)

    env._compute_reward = record_reward
    max_seconds = cfg.simulator.config.sim.max_episode_length_s
    n = args.num_envs

    def mean_se(v):
        return dict(mean=v.mean().item(), standard_error=(v.std() / math.sqrt(n)).item())

    rows = []
    for ckpt in ckpts:
        t0 = time.time()
        algo.load(str(ckpt))
        algo._restore_env_state(initial_env_state)
        policy = algo.get_inference_policy()
        raw = torch.load(ckpt, map_location="cpu", weights_only=False)
        iteration = checkpoint_iteration(ckpt)
        seeding(args.seed + 1, torch_deterministic=False)
        obs = env.reset_all()
        active = torch.ones(n, dtype=torch.bool, device=device)
        length = torch.zeros(n, device=device)
        ret = torch.zeros(n, device=device)
        totals = {k: torch.zeros(n, device=device) for k in METRIC_KEYS}
        timeouts = torch.zeros_like(active)
        steps = math.ceil(max_seconds / env.dt) + 2
        nonfinite = 0
        with torch.no_grad():
            for step in range(steps):
                obs, reward, done, info = env.step({"actions": policy(obs)})
                nonfinite += int((~torch.isfinite(reward)).sum())
                length += active
                ret += torch.nan_to_num(reward) * active
                for k in METRIC_KEYS:
                    totals[k] += torch.nan_to_num(metrics[k]) * active
                finished = active & done.bool()
                timeouts |= finished & info["time_outs"].bool()
                active &= ~done.bool()
                if not active.any():
                    break
        fell = (~timeouts) & (~active)
        rec = dict(
            checkpoint=str(ckpt), iteration=iteration,
            global_step=int(raw.get("global_step", raw.get("iter", iteration))) if isinstance(raw, dict) else iteration,
            checkpoint_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),
            eval_seed=args.seed, num_envs=n, task_sha256=task_sha, deterministic_actions=True,
            curriculum_from_checkpoint=False, censored_episodes=int(active.sum()), nonfinite_rewards=nonfinite,
            fall_fraction=fell.float().mean().item(), timeout_fraction=timeouts.float().mean().item(),
            episode_return=mean_se(ret), episode_seconds=mean_se(length * env.dt),
            # Normalized score in [0, 1]: mean raw tracking term exp(-err/sigma) over the full 20 s
            # (time after a fall counts as 0). The team script divides the step SUM by 20 s without
            # the 0.02 s step, i.e. reports 50x this value; the training log reports weight x this value.
            linear_velocity_episode_score=mean_se(totals["linear_score"] * env.dt / max_seconds),
            angular_velocity_episode_score=mean_se(totals["angular_score"] * env.dt / max_seconds),
            linear_score_trainlog_scale=mean_se(totals["linear_score"] * env.dt * lin_weight / max_seconds),
            angular_score_trainlog_scale=mean_se(totals["angular_score"] * env.dt * ang_weight / max_seconds),
            action_rate_episode_penalty=mean_se(totals["action_rate"] * env.dt / max_seconds),
            episode_planar_velocity_rmse_mps=mean_se((totals["linear_squared_error"] / length.clamp(min=1)).sqrt()),
            episode_yaw_velocity_rmse_radps=mean_se((totals["yaw_squared_error"] / length.clamp(min=1)).sqrt()),
            eval_wall_s=time.time() - t0,
        )
        (args.out / f"eval_{ckpt.stem}.json").write_text(json.dumps(rec, indent=1) + "\n")
        rows.append(rec)
        print(f"{ckpt.name}: lin={rec['linear_velocity_episode_score']['mean']:.3f} "
              f"ang={rec['angular_velocity_episode_score']['mean']:.3f} "
              f"len={rec['episode_seconds']['mean']:.1f}s fall={rec['fall_fraction']:.2f} "
              f"({rec['eval_wall_s']:.0f}s)", flush=True)

    with open(args.out / "frozen_eval.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iteration", "global_step", "lin_score", "ang_score", "lin_score_trainlog", "ang_score_trainlog",
                    "episode_s", "fall_fraction",
                    "planar_vel_rmse", "yaw_rmse", "episode_return", "eval_seed", "num_envs"])
        for r in rows:
            w.writerow([r["iteration"], r["global_step"], r["linear_velocity_episode_score"]["mean"],
                        r["angular_velocity_episode_score"]["mean"], r["linear_score_trainlog_scale"]["mean"],
                        r["angular_score_trainlog_scale"]["mean"], r["episode_seconds"]["mean"],
                        r["fall_fraction"], r["episode_planar_velocity_rmse_mps"]["mean"],
                        r["episode_yaw_velocity_rmse_radps"]["mean"], r["episode_return"]["mean"],
                        r["eval_seed"], r["num_envs"]])


if __name__ == "__main__":
    main()
