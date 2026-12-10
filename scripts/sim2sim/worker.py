"""One simulator process per frozen checkpoint/target; no training dependencies allocated.

Invoked as a file, never with python -c: Isaac Gym must import before Torch.
"""
from __future__ import annotations

import argparse
import csv
import faulthandler
import gzip
import hashlib
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim2sim.common import atomic_json, digest, file_digest, read_json, trial_conditions


def frozen_digest(actor, normalizer):
    result = hashlib.sha256()
    for module in (actor, normalizer):
        for name, value in sorted(module.state_dict().items()):
            result.update(name.encode())
            result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def flat_terrain_config(terrain, plane_mesh_type):
    """Replace training terrain settings without mutating the saved configuration."""
    from dataclasses import replace

    return replace(terrain, terrain_term=replace(
        terrain.terrain_term, mesh_type=plane_mesh_type, randomize_spawn=False,
        # Holosoma rejects mixture proportions for a plane, even if they include flat.
        terrain_config={},
        static_friction=1.0, dynamic_friction=1.0, restitution=0.0,
        terrain_move_up_ratio=0.0, terrain_move_down_ratio=0.0,
    ))


def save_mujoco_model(simulator, output):
    """Archive a compiled runtime model and its scene spec without legacy XML state."""
    import mujoco

    output = Path(output)
    binary = output / "realized_model.mjb"
    temporary = binary.with_suffix(".mjb.tmp")
    mujoco.mj_saveModel(simulator.root_model, str(temporary), None)
    if not temporary.is_file() or temporary.stat().st_size == 0:
        raise OSError("MuJoCo did not save the compiled model")
    temporary.replace(binary)
    # Holosoma compiles an MjSpec directly. mj_saveLastXML only works with the
    # legacy XML loader and fails with 'No XML model loaded' for this model.
    xml = simulator.scene_manager.world_spec.to_xml()
    if not xml.strip():
        raise ValueError("MuJoCo returned an empty scene specification")
    xml_path = output / "realized_model.xml"
    temporary = xml_path.with_suffix(".xml.tmp")
    temporary.write_text(xml, encoding="utf-8")
    temporary.replace(xml_path)
    return {
        "binary": binary.name, "binary_sha256": file_digest(binary),
        "xml": xml_path.name, "xml_sha256": file_digest(xml_path),
        "binary_source": "runtime MjModel", "xml_source": "compiled scene MjSpec",
    }


def controlled_config(saved, source, target, protocol, log_dir):
    from dataclasses import replace
    from holosoma.config_values.simulator import DEFAULTS
    from holosoma.config_types.curriculum import CurriculumManagerCfg
    from holosoma.config_types.randomization import RandomizationManagerCfg
    from holosoma.config_types.termination import TerminationManagerCfg
    from holosoma.config_types.terrain import MeshType
    from holosoma.config_values.logger import disabled
    from holosoma.evaluation.frames import observation_hook, reward_hook

    simulator = DEFAULTS[target]
    sim = replace(simulator.config.sim, fps=round(1 / protocol["physics_dt"]),
                  control_decimation=protocol["control_decimation"],
                  max_episode_length_s=protocol["episode_seconds"])
    terrain = flat_terrain_config(saved.terrain, MeshType.PLANE)
    groups = {}
    actor_angular_terms = 0
    for name, group in saved.observation.groups.items():
        terms = {}
        for term_name, term in group.terms.items():
            func, params = observation_hook(term.func, term.params, source, target)
            if func != term.func and name in saved.algo.config.actor_obs_keys:
                actor_angular_terms += 1
            terms[term_name] = replace(term, func=func, params=params)
        groups[name] = replace(group, terms=terms, enable_noise=False)
    if actor_angular_terms == 0:
        raise ValueError("No recognized actor angular-velocity observation to adapt")
    rewards = {name: replace(term, func=reward_hook(term.func)) for name, term in saved.reward.terms.items()}
    # Empty managers remove both parameter randomization and adaptive reward weights.
    return replace(
        saved, env_class="holosoma.evaluation.sim2sim_env.ControlledTransferEnv",
        simulator=replace(simulator, config=replace(simulator.config, sim=sim)), terrain=terrain,
        observation=replace(saved.observation, groups=groups),
        reward=replace(saved.reward, terms=rewards),
        randomization=RandomizationManagerCfg(), curriculum=CurriculumManagerCfg(),
        termination=TerminationManagerCfg(),
        training=replace(saved.training, num_envs=protocol["parallel_envs"], headless=True,
                         seed=protocol["evaluation_seed"], export_onnx=False, checkpoint=None),
        logger=replace(disabled, base_dir=str(log_dir), video=replace(disabled.video, enabled=False)),
    )


def load_actor(checkpoint, saved, observations, env, device):
    import torch
    from holosoma.agents.fast_sac.fast_sac import Actor
    from holosoma.agents.fast_sac.fast_sac_utils import EmpiricalNormalization

    args = saved.algo.config
    if args.use_cnn_encoder:
        raise ValueError("This protocol requires the saved state-only MLP policy")
    recorded = checkpoint["args"]
    if recorded.get("use_actor_sem", False) != args.use_actor_sem or (
        args.use_actor_sem and recorded.get("sem_group_size", 64) != args.sem_group_size
    ):
        raise ValueError("Checkpoint SEM architecture metadata mismatch")
    indices, offset = {}, 0
    for key in args.actor_obs_keys:
        width = observations[key].shape[1]
        indices[key] = {"start": offset, "end": offset + width, "size": width}
        offset += width
    if offset != checkpoint["actor_state_dict"]["net.0.weight"].shape[1]:
        raise ValueError("Observation width mismatch")
    actor = Actor(
        obs_indices=indices, obs_keys=list(args.actor_obs_keys), n_act=env.num_dof,
        num_envs=env.num_envs, hidden_dim=args.actor_hidden_dim, device=device,
        log_std_min=args.log_std_min, log_std_max=args.log_std_max,
        use_tanh=args.use_tanh, use_layer_norm=args.use_layer_norm,
        use_actor_sem=args.use_actor_sem, sem_group_size=args.sem_group_size,
    )
    actor.load_state_dict(checkpoint["actor_state_dict"], strict=True)
    nominal = env.default_dof_pos[0]
    lower = torch.tensor(saved.robot.dof_pos_lower_limit_list, device=device)
    upper = torch.tensor(saved.robot.dof_pos_upper_limit_list, device=device)
    expected_scale = torch.maximum(abs(lower - nominal), abs(upper - nominal)) / saved.robot.control.action_scale
    if not args.use_tanh:
        expected_scale = torch.ones_like(expected_scale)
    if not torch.allclose(actor.action_scale, expected_scale, atol=1e-6) or torch.count_nonzero(actor.action_bias):
        raise ValueError("Saved action scaling does not match the target robot interface")
    normalizer = EmpiricalNormalization(offset, device) if args.obs_normalization else torch.nn.Identity()
    if args.obs_normalization:
        normalizer.load_state_dict(checkpoint["obs_normalizer_state"], strict=True)
    actor.eval().requires_grad_(False)
    normalizer.eval().requires_grad_(False)
    return actor, normalizer, offset


def parity_check(actor, normalizer, width, path, use_normalization, device):
    import numpy as np
    import onnxruntime as ort
    import torch

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    probes = np.random.default_rng(0).normal(0, 0.1, (8, width)).astype(np.float32)
    probes[0] = 0
    errors = []
    for probe in probes:
        raw = torch.tensor(probe[None], device=device)
        normalized = normalizer(raw, update=False) if use_normalization else raw
        actual = actor(normalized)[0].detach().cpu().numpy()
        expected = session.run(None, {session.get_inputs()[0].name: probe[None]})[0]
        np.testing.assert_allclose(actual, expected, atol=3e-5, rtol=3e-4)
        errors.append(float(np.max(np.abs(actual - expected))))
    return {"probes": len(probes), "max_absolute_error": max(errors), "atol": 3e-5, "rtol": 3e-4}


def execute(request_path):
    request = read_json(request_path)
    target = request["target_simulator"]
    # Native import first, matching the known working file-based video launcher.
    if target == "isaacgym":
        import isaacgym  # noqa: F401
    import torch
    import yaml
    from holosoma.config_types.experiment import ExperimentConfig
    from holosoma.config_types.env import get_tyro_env_config
    from holosoma.utils.simulator_config import set_simulator_type

    output = Path(request["attempt_dir"])
    entry, protocol = request["checkpoint"], request["protocol"]
    input_root = Path(request["input_root"])
    for path_key, hash_key in [("checkpoint", "checkpoint_sha256"), ("config", "config_sha256"), ("onnx", "onnx_sha256")]:
        if file_digest(input_root / entry[path_key]) != entry[hash_key]:
            raise ValueError("Input artifact checksum mismatch: " + path_key)
    checkpoint = torch.load(input_root / entry["checkpoint"], map_location="cpu", weights_only=False)
    if int(checkpoint["global_step"]) != entry["global_step"]:
        raise ValueError("Checkpoint step differs from capture metadata")
    if not math.isclose(float(checkpoint["elapsed_wall_time_s"]), entry["actual_capture_s"], abs_tol=0.1):
        raise ValueError("Checkpoint timestamp differs from capture metadata")
    if checkpoint.get("environment_transitions", entry["environment_transitions"]) != entry["environment_transitions"]:
        raise ValueError("Checkpoint transition counter differs from verified manifest")
    saved_data = checkpoint["experiment_config"]
    yaml_data = yaml.safe_load((input_root / entry["config"]).read_text())
    reference = yaml.safe_load((input_root / request["reference_config"]).read_text())
    for key in ["robot", "action", "observation", "command", "reward", "termination"]:
        if digest(yaml_data[key]) != digest(reference[key]):
            raise ValueError("Shared training interfaces differ across selected policies: " + key)
        if digest(saved_data[key]) != digest(yaml_data[key]):
            raise ValueError("Embedded and external training interfaces disagree: " + key)
    saved = ExperimentConfig(**saved_data)
    if bool(saved.algo.config.use_actor_sem) != (entry["method"] == "sem"):
        raise ValueError("Method label and actor architecture differ")
    if saved.robot.init_state.rot != [0.0, 0.0, 0.0, 1.0]:
        raise ValueError("Expected upright identity root orientation")
    saved_source = "isaacgym" if saved.simulator.config.name == "isaacgym" else "mjwarp"
    if saved_source != entry["source_simulator"] or (
        saved_source == "mjwarp" and saved.simulator.config.mujoco_backend.value != "warp"
    ):
        raise ValueError("Checkpoint source simulator does not match its manifest label")
    config = controlled_config(saved, saved_source, target, protocol, output / "environment")
    set_simulator_type(config.simulator)
    # Only now may modules resolve simulator-dependent drawing functions.
    from holosoma.evaluation.sim2sim_env import ControlledTransferEnv
    from holosoma.utils.common import seeding

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required; CPU fallback is not part of this protocol")
    seeding(protocol["evaluation_seed"], torch_deterministic=False)
    config.save_config(str(output / "evaluation_config.yaml"))
    env = ControlledTransferEnv(get_tyro_env_config(config), device="cuda:0", protocol=protocol)
    if target == "mjwarp" and type(env.simulator.backend).__name__ != "WarpBackend":
        raise RuntimeError("MuJoCo Warp silently fell back to another backend")
    joint_control = env.action_manager.get_term("joint_control")
    if joint_control.action_queue is not None or joint_control._randomize_torque_rfi:
        raise ValueError("Action delay or torque randomization is unexpectedly active")
    for scales in (joint_control._kp_scale, joint_control._kd_scale):
        if not torch.equal(scales, torch.ones_like(scales)):
            raise ValueError("Actuator gains are unexpectedly randomized")
    for name in env.reward_manager.active_terms:
        if env.reward_manager.get_term_cfg(name).weight != config.reward.terms[name].weight:
            raise ValueError("Reward weights changed during setup")
    cases = {case["name"]: case for case in protocol["cases"]}
    first = next(name for name, ids in request["missing"].items() if ids)
    trials = trial_conditions(protocol, first, list(saved.robot.dof_names))
    observations = env.begin_case(cases[first], trials, request["missing"][first])
    actor, normalizer, width = load_actor(checkpoint, saved, observations, env, "cuda:0")
    frozen = frozen_digest(actor, normalizer)
    with torch.no_grad():
        parity = parity_check(actor, normalizer, width, input_root / entry["onnx"],
                              saved.algo.config.obs_normalization, "cuda:0")
    audit = {
        "checkpoint": entry, "target_simulator": target, "parity": parity, "frozen_sha256": frozen,
        "joint_names": list(env.dof_names), "control_dt_s": env.dt,
        "observation_terms": {name: sorted(group.terms) for name, group in saved.observation.groups.items()},
        "kp": env.p_gains.cpu().tolist(), "kd": env.d_gains.cpu().tolist(),
        "action_scales": env.action_scales.cpu().tolist(), "actor_action_scale": actor.action_scale.cpu().tolist(),
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "normalization_updates": False,
        "policy_mode": "deterministic tanh(mean)", "training_state_restored": False,
        "coordinate_adapter": {
            "version": protocol["coordinate_adapter"], "policy_source_simulator": saved_source,
            "target_simulator": target, "physical_metrics": "body-frame angular velocity",
            "initial_angular_velocity": "world-frame physical vector, converted to native API",
            "source_policy_convention_preserved": True,
        },
    }
    atomic_json(output / "audit.json", audit)
    if target == "mjwarp":
        audit["model_artifacts"] = save_mujoco_model(env.simulator, output)
        atomic_json(output / "audit.json", audit)
    horizon = round(protocol["episode_seconds"] / env.dt)
    for name, requested_ids in request["missing"].items():
        if not requested_ids:
            continue
        print(f"START case={name} trials={requested_ids}", flush=True)
        trials = trial_conditions(protocol, name, list(saved.robot.dof_names))
        atomic_json(output / "initial_conditions" / (name + ".json"), trials)
        observations = env.begin_case(cases[name], trials, requested_ids)
        before = frozen_digest(actor, normalizer)
        started = time.monotonic()
        with torch.no_grad():
            for step in range(horizon):
                raw = torch.cat([observations[key] for key in saved.algo.config.actor_obs_keys], dim=1)
                if not torch.isfinite(raw).all():
                    raise FloatingPointError("Nonfinite actor observation")
                normalized = normalizer(raw, update=False) if saved.algo.config.obs_normalization else raw
                actions = actor(normalized)[0]
                if not torch.isfinite(actions).all():
                    raise FloatingPointError("Nonfinite actor action")
                observations, _, _, _ = env.step({"actions": actions})
                if step % 50 == 0 or not env.active.any():
                    atomic_json(output / "progress.json", {
                        "case": name, "control_steps": step + 1,
                        "completed_trials": len(env.records), "requested_trials": len(requested_ids),
                        "updated_unix_s": time.time(),
                    })
                if not env.active.any():
                    break
        if set(env.records) != set(requested_ids):
            raise RuntimeError("Evaluation ended without every requested episode")
        torch.cuda.synchronize()
        after = frozen_digest(actor, normalizer)
        if before != after or before != frozen:
            raise RuntimeError("Frozen actor/normalization state changed")
        records = [env.records[index] for index in sorted(env.records)]
        telemetry_path = output / "telemetry" / (name + ".csv.gz")
        telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(telemetry_path, "wt", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(env.telemetry[0]))
            writer.writeheader()
            writer.writerows(env.telemetry)
        atomic_json(output / "cases" / (name + ".json"), {
            "fingerprint": request["fingerprint"], "case": name, "episodes": records,
            "command": cases[name]["command"], "parallel_envs": env.num_envs,
            "initial_conditions_sha256": digest(trials), "initial_state_audit": env.initial_state_audit,
            "coordinate_adapter": protocol["coordinate_adapter"],
            "records_sha256": digest(records), "frozen_before": before, "frozen_after": after,
            "duration_wall_s": time.monotonic() - started, "parity": parity,
        })
        print(f"FINISHED case={name} episodes={len(records)}", flush=True)
    atomic_json(output / "worker_result.json", {"status": "success", "fingerprint": request["fingerprint"]})


def main():
    faulthandler.enable(all_threads=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    try:
        execute(args.request)
    except BaseException as error:
        import traceback
        traceback.print_exc()
        request = read_json(args.request)
        atomic_json(Path(request["attempt_dir"]) / "error.json", {
            "type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc(),
        })
        raise


if __name__ == "__main__":
    main()
