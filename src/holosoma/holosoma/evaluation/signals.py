"""Tensor bindings for the fixed source-aware policy coordinate adapter."""
from __future__ import annotations

from holosoma.evaluation.frames import native_to_body, native_to_policy
from holosoma.utils.rotations import quat_rotate_inverse
from holosoma.utils.safe_torch_import import torch


def inverse_rotate(quaternion, vector):
    return quat_rotate_inverse(quaternion, vector, w_last=True)


def physical_base_ang_vel(env):
    raw = env.simulator.robot_root_states[:, 10:13]
    return native_to_body(raw, env.base_quat, env.target_simulator, inverse_rotate)


def policy_base_ang_vel(env, source_simulator, target_simulator):
    if target_simulator != env.target_simulator:
        raise ValueError("Observation adapter and active simulator disagree")
    raw = env.simulator.robot_root_states[:, 10:13]
    return native_to_policy(raw, env.base_quat, source_simulator, target_simulator, inverse_rotate)


def tracking_ang_vel(env, tracking_sigma=0.25):
    error = (env.command_manager.commands[:, 2] - physical_base_ang_vel(env)[:, 2]) ** 2
    return torch.exp(-error / tracking_sigma)


def penalty_ang_vel_xy(env):
    return (physical_base_ang_vel(env)[:, :2] ** 2).sum(dim=1)
