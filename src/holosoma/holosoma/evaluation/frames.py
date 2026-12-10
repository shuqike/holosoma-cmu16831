"""Stateless angular-velocity conversions; no Torch or simulator imports.

Quaternion rotations are supplied by the caller. Isaac Gym root angular
velocity is world-relative; the current MuJoCo view exposes body-relative qvel.
The saved MuJoCo policies were trained with an additional inverse rotation in
Holosoma's observation helper. Preserve that learned interface during transfer.
"""
from __future__ import annotations

ADAPTER_VERSION = "source-aware-angular-v1"
SIMULATORS = {"isaacgym", "mjwarp"}
BASE_ANGULAR_OBSERVATION = "holosoma.managers.observation.terms.locomotion:base_ang_vel"
ANGULAR_REWARDS = {
    "holosoma.managers.reward.terms.locomotion:tracking_ang_vel":
        "holosoma.evaluation.signals:tracking_ang_vel",
    "holosoma.managers.reward.terms.locomotion:penalty_ang_vel_xy":
        "holosoma.evaluation.signals:penalty_ang_vel_xy",
}


def validate_simulator(simulator):
    if simulator not in SIMULATORS:
        raise ValueError("Unsupported angular-velocity convention: " + str(simulator))


def native_to_body(raw, quaternion, target, inverse_rotate):
    """Physical angular velocity in the body's axes, for metrics and rewards."""
    validate_simulator(target)
    return inverse_rotate(quaternion, raw) if target == "isaacgym" else raw


def native_to_world(raw, quaternion, target, rotate):
    validate_simulator(target)
    return rotate(quaternion, raw) if target == "mjwarp" else raw


def world_to_native(world, quaternion, target, inverse_rotate):
    """Set the same physical initial spin through each backend's native API."""
    validate_simulator(target)
    return inverse_rotate(quaternion, world) if target == "mjwarp" else world


def native_to_policy(raw, quaternion, source, target, inverse_rotate):
    """Reproduce the source policy's learned observation, on either backend."""
    validate_simulator(source)
    body = native_to_body(raw, quaternion, target, inverse_rotate)
    return inverse_rotate(quaternion, body) if source == "mjwarp" else body


def observation_hook(func, params, source, target):
    """Keep term order/scaling intact; replace only the angular-velocity signal."""
    validate_simulator(source)
    validate_simulator(target)
    if func != BASE_ANGULAR_OBSERVATION:
        return func, dict(params)
    return "holosoma.evaluation.signals:policy_base_ang_vel", {
        **params, "source_simulator": source, "target_simulator": target,
    }


def reward_hook(func):
    """Use physical body-frame angular velocity with unchanged reward formulas."""
    return ANGULAR_REWARDS.get(func, func)
