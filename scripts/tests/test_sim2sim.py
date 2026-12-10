"""Simulator-free tests; use --confcutdir=scripts/tests to avoid root conftest."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim2sim.common import atomic_json, digest, load_protocol, trial_conditions, verified_case
from sim2sim.prepare import prepare
from sim2sim.runner import collected, job_description, missing_trials, phase_entries
from sim2sim.analyze import estimate, summarize, transfer_differences


def episode(case="forward", trial=0, fall=False):
    return {"case": case, "trial_id": trial, "steps": 1000 if not fall else 500,
            "duration_s": 20.0 if not fall else 10.0, "end_reason": "fall" if fall else "timeout",
            "fall_fraction": int(fall), "planar_velocity_rmse_mps": 0.1,
            "yaw_velocity_rmse_radps": 0.2, "linear_tracking_score": 0.8 if not fall else 0.4,
            "yaw_tracking_score": 0.7 if not fall else 0.35, "episode_return": 100.0}


def case_result(records, fingerprint="job"):
    return {"fingerprint": fingerprint, "case": records[0]["case"], "episodes": records,
            "records_sha256": digest(records), "frozen_before": "weights", "frozen_after": "weights",
            "command": next(c["command"] for c in load_protocol()["cases"] if c["name"] == records[0]["case"]),
            "parallel_envs": 64, "initial_conditions_sha256": "fixture-initial-conditions",
            "coordinate_adapter": load_protocol()["coordinate_adapter"]}


def test_common_trials_are_reproducible_and_nonidentical():
    protocol = load_protocol()
    first = trial_conditions(protocol, "forward", ["a", "b"])
    assert first == trial_conditions(protocol, "forward", ["a", "b"])
    assert first[0] != first[1]
    assert len(first) == 64
    assert all(abs(t["joint_offsets"]["a"]) <= 0.02 for t in first)


def test_manifest_has_eighty_jobs_and_eight_pilot_jobs():
    protocol = load_protocol()
    entries = [{"source_simulator": source, "method": method, "training_seed": seed, "milestone_s": mark}
               for source in protocol["source_simulators"] for method in protocol["methods"]
               for seed in protocol["training_seeds"] for mark in protocol["milestones_s"]]
    manifest = {"protocol": protocol, "checkpoints": entries}
    full, pilot = phase_entries(manifest, "full"), phase_entries(manifest, "pilot")
    assert len(full) == 80 and len(pilot) == 8
    assert all(e["training_seed"] == 1 and e["milestone_s"] == 900 for e, _ in pilot)
    assert all(e["source_simulator"] == target for e, target in full[:40])


def test_verified_case_rejects_corruption(tmp_path):
    path = tmp_path / "case.json"
    result = case_result([episode()])
    atomic_json(path, result)
    assert verified_case(path, "job", "forward", load_protocol()) == result["episodes"]
    result["episodes"][0]["duration_s"] = 12
    atomic_json(path, result)
    with pytest.raises(ValueError, match="corrupt"):
        verified_case(path, "job", "forward", load_protocol())


@pytest.mark.parametrize("mutation", ["weights", "identity", "duplicate", "nan", "premature", "fall"])
def test_verified_case_rejects_invalid_results(tmp_path, mutation):
    rows = [episode()]
    result = case_result(rows)
    if mutation == "weights": result["frozen_after"] = "changed"
    if mutation == "identity": result["fingerprint"] = "other"
    if mutation == "duplicate": rows.append(episode())
    if mutation == "nan": rows[0]["duration_s"] = -1
    if mutation == "premature": rows[0].update(steps=500, duration_s=10.0)
    if mutation == "fall": rows[0]["fall_fraction"] = 1
    result["records_sha256"] = digest(rows)
    path = tmp_path / "case.json"
    atomic_json(path, result)
    with pytest.raises(ValueError):
        verified_case(path, "job", "forward", load_protocol())


@pytest.mark.parametrize("duration", [19.999999552965164, 20.000000447034836])
def test_complete_timeout_accepts_float32_timestep_roundoff_and_is_reused(tmp_path, duration):
    row = episode()
    row["duration_s"] = duration
    path = tmp_path / "attempts/first/cases/forward.json"
    atomic_json(path, case_result([row]))
    assert verified_case(path, "job", "forward", load_protocol()) == [row]
    records, invalid = collected(tmp_path, "job", load_protocol())
    assert not invalid
    assert 0 not in missing_trials(records, 8)["forward"]


@pytest.mark.parametrize("steps,duration", [(999, 19.98), (999, 20.0), (1000, 19.999), (1001, 20.02)])
def test_timeout_tolerance_does_not_accept_incomplete_or_inconsistent_episodes(tmp_path, steps, duration):
    row = episode()
    row.update(steps=steps, duration_s=duration)
    path = tmp_path / "case.json"
    atomic_json(path, case_result([row]))
    with pytest.raises(ValueError):
        verified_case(path, "job", "forward", load_protocol())


def test_completed_pilot_episodes_are_reused_by_full_run(tmp_path):
    result = case_result([episode(trial=i) for i in range(8)])
    atomic_json(tmp_path / "attempts/first/cases/forward.json", result)
    rows, errors = collected(tmp_path, "job", load_protocol())
    assert not errors
    assert missing_trials(rows, 8)["forward"] == []
    assert missing_trials(rows, 64)["forward"] == list(range(8, 64))
    assert missing_trials(rows, 64)["lateral_left"] == list(range(64))


def test_partial_failed_attempt_preserves_completed_cases(tmp_path):
    atomic_json(tmp_path / "attempts/first/run.json", {"status": "failed"})
    atomic_json(tmp_path / "attempts/first/cases/forward.json", case_result([episode()]))
    (tmp_path / "attempts/first/cases/lateral_left.json.tmp").write_text("partial")
    rows, errors = collected(tmp_path, "job", load_protocol())
    assert len(rows["forward"]) == 1 and not rows["lateral_left"] and not errors


def test_conflicting_episodes_are_not_silently_chosen(tmp_path):
    atomic_json(tmp_path / "attempts/a/cases/forward.json", case_result([episode()]))
    row = episode(); row["episode_return"] = 101
    atomic_json(tmp_path / "attempts/b/cases/forward.json", case_result([row]))
    with pytest.raises(ValueError, match="Conflicting"):
        collected(tmp_path, "job", load_protocol())


def test_changed_job_identity_invalidates_old_outputs(tmp_path):
    atomic_json(tmp_path / "attempts/first/cases/forward.json", case_result([episode()]))
    rows, errors = collected(tmp_path, "new_job", load_protocol())
    assert not rows["forward"] and errors
    assert job_description({"key": "a"}, "mjwarp", {"identity": "old"})["fingerprint"] != job_description(
        {"key": "a"}, "mjwarp", {"identity": "new"}
    )["fingerprint"]


def test_seed_bootstrap_and_paired_effect():
    mean, lo, hi = estimate([1, 2, 3, 4, 5])
    assert mean == 3 and lo < mean < hi
    assert estimate([3]) == (3, None, None)
    rows = []
    for seed in range(1, 6):
        for method, offset in [("baseline", 0), ("sem", 0.1)]:
            row = episode()
            row.update(source_simulator="isaacgym", target_simulator="mjwarp", milestone_s=900,
                       method=method, case="overall", training_seed=seed)
            row["linear_tracking_score"] = seed / 10 + offset
            rows.append(row)
    _, paired = summarize(rows, "full", load_protocol())
    result = next(r for r in paired if r["metric"] == "linear_tracking_score")
    assert result["n_training_seeds"] == 5
    assert result["sem_minus_baseline"] == pytest.approx(0.1)
    assert result["ci_low"] == pytest.approx(0.1)


def test_transfer_interaction_is_paired_with_source_control():
    protocol = load_protocol(); protocol["cases"] = [{"name": "forward"}]
    rows = []
    for source in protocol["source_simulators"]:
        for target in protocol["target_simulators"]:
            for method in protocol["methods"]:
                row = episode()
                score = 0.8 if source == target else (0.7 if method == "sem" else 0.6)
                row.update(source_simulator=source, target_simulator=target, milestone_s=900,
                           method=method, training_seed=1, linear_tracking_score=score)
                for case in ["forward", "overall"]:
                    rows.append({**row, "case": case})
    _, differences = transfer_differences(rows, protocol)
    effects = [r for r in differences if r["metric"] == "linear_tracking_score"]
    assert all(r["sem_transfer_change_minus_baseline_transfer_change"] == pytest.approx(0.1) for r in effects)


def fake_training_inputs(tmp_path):
    protocol = load_protocol()
    protocol.update(source_simulators=["isaacgym"], target_simulators=["isaacgym"],
                    methods=["baseline"], training_seeds=[1], milestones_s=[900])
    bucket = tmp_path / "inputs/isaacgym/budget_1800s"
    run = bucket / "run_baseline_seed1"
    training = run / "training/project/run"
    training.mkdir(parents=True)
    (training / "model.pt").write_bytes(b"fixture checkpoint, never loaded")
    (training / "model.onnx").write_bytes(b"fixture ONNX, never loaded")
    (training / "holosoma_config.yaml").write_text("robot: fixture\n")
    atomic_json(run / "run.json", {"status": "finished", "return_code": 0, "revision": "fixture"})
    atomic_json(bucket / "comparison/selected_runs.json", {"runs": [
        {"variant": "baseline", "seed": 1, "path": "/old/machine/run_baseline_seed1"}
    ]})
    capture = {"requested_elapsed_s": 900, "step": 12, "checkpoint": "model.pt", "onnx": "model.onnx",
               "checkpoint_elapsed_wall_time_s": 895, "checkpoint_within_requested_time": True}
    atomic_json(training / "timestamps.json", {"pre_target_records": [capture]})
    (training / "observations.jsonl").write_text(json.dumps({
        "step": 12, "elapsed_wall_time_s": 894.9, "scalars": {"Train/num_samples": 53248}
    }) + "\n")
    return protocol, bucket, training


def test_preparation_uses_existing_metadata_and_relative_paths(tmp_path):
    protocol, _, _ = fake_training_inputs(tmp_path)
    output = tmp_path / "pack"
    prepare(tmp_path / "inputs", output, protocol)
    data = json.loads((output / "manifest.json").read_text())
    row = data["checkpoints"][0]
    assert row["environment_transitions"] == 53248
    assert row["actual_capture_s"] == 895
    assert not Path(row["checkpoint"]).is_absolute()
    assert (output / row["checkpoint"]).exists()
    first = data["identity"]
    prepare(tmp_path / "inputs", output, protocol)
    assert json.loads((output / "manifest.json").read_text())["identity"] == first


def test_preparation_rejects_late_checkpoints(tmp_path):
    protocol, _, training = fake_training_inputs(tmp_path)
    path = training / "timestamps.json"
    data = json.loads(path.read_text())
    data["pre_target_records"][0]["checkpoint_elapsed_wall_time_s"] = 900.1
    atomic_json(path, data)
    with pytest.raises(ValueError, match="deadline"):
        prepare(tmp_path / "inputs", tmp_path / "pack", protocol)


def test_episode_metric_units_and_zero_credit_after_fall():
    import importlib.util
    path = Path(__file__).resolve().parents[2] / "src/holosoma/holosoma/evaluation/metrics.py"
    spec = importlib.util.spec_from_file_location("portable_metrics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Constant (3,4) m/s planar error and 3 rad/s yaw error, ending at 10/20 s.
    record = module.episode_metrics("forward", 0, 500, 0.02, 20, True,
                                    [25*500, 9*500, 500, 500, 10])
    assert record["planar_velocity_rmse_mps"] == 5
    assert record["yaw_velocity_rmse_radps"] == 3
    assert record["duration_s"] == 10
    assert record["linear_tracking_score"] == 0.5
    assert record["fall_fraction"] == 1


def runner_fixture(tmp_path):
    from types import SimpleNamespace
    protocol = load_protocol()
    protocol["cases"] = [protocol["cases"][0]]
    protocol["target_simulators"] = ["isaacgym"]
    entry = {"key": "fixture", "source_simulator": "isaacgym", "method": "baseline",
             "training_seed": 1, "milestone_s": 900, "config": "config.yaml"}
    manifest = {"protocol": protocol, "checkpoints": [entry]}
    args = SimpleNamespace(manifest=tmp_path/"inputs/manifest.json", output_root=tmp_path,
                           job_timeout_seconds=60)
    return args, {"identity": "fixture-study"}, manifest


def test_zero_exit_without_records_is_failure(tmp_path, monkeypatch):
    from sim2sim import runner
    args, study, manifest = runner_fixture(tmp_path)
    class EmptyWorker:
        pid = 123
        def __init__(self, *a, **k): pass
        def wait(self, **kwargs): return 0
    monkeypatch.setattr(runner.subprocess, "Popen", EmptyWorker)
    assert not runner.run_phase(args, tmp_path, study, manifest, {"isaacgym": Path(sys.executable)}, 0, "pilot")
    status = json.loads((tmp_path/"jobs/fixture_to_isaacgym/status.json").read_text())
    assert status["status"] == "failed" and status["returncode"] == 0


def test_runner_fills_only_missing_episodes_and_then_skips(tmp_path, monkeypatch):
    from sim2sim import runner
    args, study, manifest = runner_fixture(tmp_path)
    entry = manifest["checkpoints"][0]
    job = job_description(entry, "isaacgym", study)
    directory = tmp_path/"jobs/fixture_to_isaacgym"
    atomic_json(directory/"attempts/pilot/cases/forward.json",
                case_result([episode(trial=i) for i in range(8)], job["fingerprint"]))
    calls = []
    class PublishingWorker:
        pid = 123
        def __init__(self, command, **kwargs):
            self.request = json.loads(Path(command[-1]).read_text())
            calls.append(self.request["missing"])
        def wait(self, **kwargs):
            output = Path(self.request["attempt_dir"])
            for name, ids in self.request["missing"].items():
                atomic_json(output/"cases"/(name+".json"),
                            case_result([episode(name, i) for i in ids], self.request["fingerprint"]))
            atomic_json(output/"worker_result.json", {"status": "success", "fingerprint": self.request["fingerprint"]})
            return 0
    monkeypatch.setattr(runner.subprocess, "Popen", PublishingWorker)
    assert runner.run_phase(args, tmp_path, study, manifest, {"isaacgym": Path(sys.executable)}, 0, "full")
    assert calls == [{"forward": list(range(8,64))}]
    assert runner.run_phase(args, tmp_path, study, manifest, {"isaacgym": Path(sys.executable)}, 0, "full")
    assert len(calls) == 1


def test_complete_matrix_analysis_uses_all_25600_episodes(tmp_path, monkeypatch):
    from sim2sim.analyze import analyze
    from sim2sim.runner import job_location
    protocol = load_protocol()
    entries = []
    for source in protocol["source_simulators"]:
        for method in protocol["methods"]:
            for seed in protocol["training_seeds"]:
                for mark in protocol["milestones_s"]:
                    entries.append({"key": f"{source}_{method}_{seed}_{mark}", "source_simulator": source,
                                    "method": method, "training_seed": seed, "milestone_s": mark,
                                    "actual_capture_s": mark-5, "environment_transitions": 10000000,
                                    "checkpoint_sha256": "synthetic"})
    manifest = {"protocol": protocol, "checkpoints": entries}
    study = {"identity": "synthetic"}
    study_dir = tmp_path/"study_synthetic"
    atomic_json(tmp_path/"latest.json", {"study": study_dir.name})
    atomic_json(study_dir/"study.json", study)
    atomic_json(study_dir/"manifest.json", manifest)
    for entry, target in phase_entries(manifest, "full"):
        job = job_description(entry, target, study)
        directory = job_location(study_dir, entry, target)
        for case in protocol["cases"]:
            rows = [episode(case["name"], trial) for trial in range(64)]
            score = 0.8 if target == entry["source_simulator"] else (0.7 if entry["method"] == "sem" else 0.6)
            for row in rows:
                row["linear_tracking_score"] = score - entry["training_seed"] * 0.01
            atomic_json(directory/"attempts/synthetic/cases"/(case["name"]+".json"),
                        case_result(rows, job["fingerprint"]))
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path/"matplotlib-cache"))
    analyze(tmp_path, "full")
    output = study_dir/"analysis/full"
    result = json.loads((output/"analysis.json").read_text())
    assert result["episode_count"] == 25600
    import csv
    paired = list(csv.DictReader((output/"paired_method_differences.csv").open()))
    effect = next(r for r in paired if r["source_simulator"] == "isaacgym" and r["target_simulator"] == "mjwarp"
                  and r["metric"] == "linear_tracking_score" and r["case"] == "overall")
    assert int(effect["n_training_seeds"]) == 5
    assert float(effect["sem_minus_baseline"]) == pytest.approx(0.1)
    assert (output/"comparison_900s.pdf").stat().st_size > 1000
    assert (output/"comparison_1800s.png").stat().st_size > 1000


def test_resume_rejects_different_initial_conditions_even_for_disjoint_trials(tmp_path):
    first = case_result([episode(trial=0)])
    second = case_result([episode(trial=1)])
    second["initial_conditions_sha256"] = "different-initial-conditions"
    atomic_json(tmp_path/"attempts/a/cases/forward.json", first)
    atomic_json(tmp_path/"attempts/b/cases/forward.json", second)
    with pytest.raises(ValueError, match="Initial conditions"):
        collected(tmp_path, "job", load_protocol())


def test_plotting_edits_do_not_invalidate_simulation_identity():
    from sim2sim.common import evaluation_inventory
    inventory = {"scripts/sim2sim/worker.py": "worker", "scripts/sim2sim/analyze.py": "plot-v1",
                 "src/holosoma/holosoma/evaluation/sim2sim_env.py": "environment"}
    changed = {**inventory, "scripts/sim2sim/analyze.py": "plot-v2"}
    assert digest(evaluation_inventory(inventory)) == digest(evaluation_inventory(changed))
    changed["scripts/sim2sim/worker.py"] = "new-worker"
    assert digest(evaluation_inventory(inventory)) != digest(evaluation_inventory(changed))


def test_status_inspection_does_not_write_shared_progress(tmp_path):
    from sim2sim.runner import inspect_phase
    args, study, manifest = runner_fixture(tmp_path)
    statuses = inspect_phase(tmp_path, study, manifest, "pilot", publish=False)
    assert statuses[0]["status"] == "pending"
    assert not (tmp_path/"pilot_status.json").exists()


def load_frame_helpers():
    import importlib.util
    path = Path(__file__).resolve().parents[2] / "src/holosoma/holosoma/evaluation/frames.py"
    spec = importlib.util.spec_from_file_location("portable_frames", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frame_fixture(orientation):
    import math
    import numpy as np
    if orientation == "identity":
        quaternion = np.array([0.0, 0.0, 0.0, 1.0])
    else:
        axis = np.array([0.0, 0.0, 1.0]) if orientation == "yaw90" else np.array([1.0, 2.0, 3.0])
        axis = axis / np.linalg.norm(axis)
        angle = math.pi / 2 if orientation == "yaw90" else 0.8
        quaternion = np.r_[axis * math.sin(angle / 2), math.cos(angle / 2)]
    x, y, z, w = quaternion
    rotation = np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])
    return quaternion, rotation


@pytest.mark.parametrize("source", ["isaacgym", "mjwarp"])
@pytest.mark.parametrize("target", ["isaacgym", "mjwarp"])
@pytest.mark.parametrize("orientation", ["identity", "yaw90", "tilted"])
def test_coordinate_adapter_preserves_source_policy_input(source, target, orientation):
    import numpy as np
    frames = load_frame_helpers()
    quaternion, rotation = frame_fixture(orientation)
    world = np.array([0.3, -0.7, 0.9])
    body = rotation.T @ world
    native = world if target == "isaacgym" else body
    inverse = lambda q, vector: rotation.T @ vector
    actual = frames.native_to_policy(native, quaternion, source, target, inverse)
    expected = body if source == "isaacgym" else rotation.T @ body
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    if source == target:
        # The existing training helper inverse-rotates the backend's raw vector.
        np.testing.assert_allclose(actual, inverse(quaternion, native), atol=1e-12)


@pytest.mark.parametrize("target", ["isaacgym", "mjwarp"])
@pytest.mark.parametrize("orientation", ["identity", "yaw90", "tilted"])
def test_initial_angular_velocity_has_same_physical_world_meaning(target, orientation):
    import numpy as np
    frames = load_frame_helpers()
    quaternion, rotation = frame_fixture(orientation)
    world = np.array([0.01, -0.02, 0.015])
    inverse = lambda q, vector: rotation.T @ vector
    rotate = lambda q, vector: rotation @ vector
    native = frames.world_to_native(world, quaternion, target, inverse)
    recovered = frames.native_to_world(native, quaternion, target, rotate)
    np.testing.assert_allclose(recovered, world, atol=1e-12)
    np.testing.assert_allclose(frames.native_to_body(native, quaternion, target, inverse),
                               rotation.T @ world, atol=1e-12)


def test_sideways_tipping_after_quarter_turn_concrete_example():
    import numpy as np
    frames = load_frame_helpers()
    quaternion, rotation = frame_fixture("yaw90")
    inverse = lambda q, vector: rotation.T @ vector
    world = np.array([0.0, 1.0, 0.0])
    mujoco_native = np.array([1.0, 0.0, 0.0])
    np.testing.assert_allclose(
        frames.native_to_policy(mujoco_native, quaternion, "isaacgym", "mjwarp", inverse),
        [1.0, 0.0, 0.0], atol=1e-12,
    )
    np.testing.assert_allclose(
        frames.native_to_policy(world, quaternion, "mjwarp", "isaacgym", inverse),
        [0.0, -1.0, 0.0], atol=1e-12,
    )


def test_adapter_hooks_preserve_observation_layout_and_reward_parameters():
    frames = load_frame_helpers()
    function, params = frames.observation_hook(frames.BASE_ANGULAR_OBSERVATION, {}, "mjwarp", "isaacgym")
    assert function == "holosoma.evaluation.signals:policy_base_ang_vel"
    assert params == {"source_simulator": "mjwarp", "target_simulator": "isaacgym"}
    original = {"scale": 0.25}
    assert frames.observation_hook("unchanged", original, "isaacgym", "mjwarp") == ("unchanged", original)
    assert frames.reward_hook("holosoma.managers.reward.terms.locomotion:tracking_ang_vel") == "holosoma.evaluation.signals:tracking_ang_vel"
    assert frames.reward_hook("holosoma.managers.reward.terms.locomotion:penalty_ang_vel_xy") == "holosoma.evaluation.signals:penalty_ang_vel_xy"
    assert frames.reward_hook("unchanged") == "unchanged"
    assert original == {"scale": 0.25}


def test_results_without_coordinate_adapter_cannot_be_reused(tmp_path):
    result = case_result([episode()])
    result.pop("coordinate_adapter")
    path = tmp_path / "case.json"
    atomic_json(path, result)
    with pytest.raises(ValueError, match="coordinate adapter"):
        verified_case(path, "job", "forward", load_protocol())


def test_worker_uses_requested_environment_tools(tmp_path, monkeypatch):
    import os
    import shutil
    from sim2sim import runner
    args, study, manifest = runner_fixture(tmp_path)
    environment_bin = tmp_path / "hsgym/bin"
    environment_bin.mkdir(parents=True)
    ninja = environment_bin / "ninja"
    ninja.write_text("#!/bin/sh\nexit 0\n")
    ninja.chmod(0o755)
    interpreter = environment_bin / "python"
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setenv("CONDA_PREFIX", "/wrong-parent-environment")
    calls = []
    class InspectingWorker:
        pid = 123
        def __init__(self, command, **kwargs):
            environment = kwargs["env"]
            assert command[0] == str(interpreter)
            assert environment["PATH"].split(os.pathsep)[0] == str(environment_bin)
            assert shutil.which("ninja", path=environment["PATH"]) == str(ninja)
            assert environment["CONDA_PREFIX"] == str(environment_bin.parent)
            calls.append(environment)
        def wait(self, **kwargs):
            return 1  # No actual subprocess, simulator, or policy is launched.
    monkeypatch.setattr(runner.subprocess, "Popen", InspectingWorker)
    assert not runner.run_phase(args, tmp_path, study, manifest, {"isaacgym": interpreter}, 0, "pilot")
    assert len(calls) == 1
    saved = next((tmp_path/"jobs/fixture_to_isaacgym/attempts").glob("*/environment.json"))
    assert json.loads(saved.read_text())["CONDA_PREFIX"] == str(environment_bin.parent)


@pytest.mark.parametrize("mixture", [{"flat": 0.2, "low_obstacles": 0.2, "rough": 0.6}, {}])
def test_flat_evaluation_terrain_discards_training_mixture_without_mutation(mixture):
    from dataclasses import dataclass, field
    from sim2sim.worker import flat_terrain_config

    @dataclass(frozen=True)
    class TerrainTerm:
        mesh_type: str = "trimesh"
        terrain_config: dict = field(default_factory=dict)
        randomize_spawn: bool = True
        static_friction: float = 0.7
        dynamic_friction: float = 0.6
        restitution: float = 0.1
        terrain_move_up_ratio: float = 0.8
        terrain_move_down_ratio: float = 0.3
        terrain_length: float = 8.0

    @dataclass(frozen=True)
    class TerrainManager:
        terrain_term: TerrainTerm

    saved = TerrainManager(TerrainTerm(terrain_config=dict(mixture)))
    controlled = flat_terrain_config(saved, "plane")
    term = controlled.terrain_term
    assert term.mesh_type == "plane" and term.terrain_config == {}
    assert not term.randomize_spawn
    assert term.static_friction == term.dynamic_friction == 1.0
    assert term.restitution == term.terrain_move_up_ratio == term.terrain_move_down_ratio == 0.0
    assert term.terrain_length == saved.terrain_term.terrain_length
    assert flat_terrain_config(controlled, "plane") == controlled
    assert saved.terrain_term.mesh_type == "trimesh"
    assert saved.terrain_term.terrain_config == mixture
    assert saved.terrain_term.randomize_spawn
    assert term.terrain_config is not saved.terrain_term.terrain_config


@pytest.mark.parametrize("delay_enabled", [None, False, True])
@pytest.mark.parametrize("has_queue", [False, True])
@pytest.mark.parametrize("env_ids", [None, [0, 2]])
def test_joint_control_reset_with_and_without_randomization(monkeypatch, delay_enabled, has_queue, env_ids):
    """Run the real reset methods with array buffers and no Torch/simulator import."""
    import importlib.util
    import types
    import numpy as np

    torch_stub = types.ModuleType("torch")
    safe_import = types.ModuleType("holosoma.utils.safe_torch_import")
    safe_import.torch = torch_stub
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setitem(sys.modules, safe_import.__name__, safe_import)
    action_dir = Path(__file__).resolve().parents[2] / "src/holosoma/holosoma/managers/action"

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    load("holosoma.managers.action.base", action_dir / "base.py")
    action_module = load("portable_joint_control", action_dir / "terms/joint_control.py")

    class Buffer:
        def __init__(self):
            self.values = np.full((3, 2), 5.0)

        def zero_(self):
            self.values.fill(0)

        def __setitem__(self, key, value):
            self.values[key] = value

    term = object.__new__(action_module.JointPositionActionTerm)
    term.env = types.SimpleNamespace()
    if delay_enabled is not None:
        term.env._randomize_ctrl_delay = delay_enabled
    term._raw_actions, term._processed_actions = Buffer(), Buffer()
    term.torques, term._prev_dof_vel = Buffer(), Buffer()
    term.action_queue = Buffer() if has_queue else None
    term.reset(env_ids)

    expected = np.full((3, 2), 5.0)
    expected[slice(None) if env_ids is None else env_ids] = 0
    for buffer in (term._raw_actions, term._processed_actions, term.torques, term._prev_dof_vel):
        np.testing.assert_array_equal(buffer.values, expected)
    if has_queue:
        np.testing.assert_array_equal(term.action_queue.values, expected if delay_enabled else 5.0)


def model_export_fixture(monkeypatch):
    import types

    model = object()
    spec = types.SimpleNamespace(to_xml=lambda: '<mujoco model="synthetic"/>')
    simulator = types.SimpleNamespace(root_model=model, scene_manager=types.SimpleNamespace(world_spec=spec))
    api = types.ModuleType("mujoco")

    def save_binary(actual_model, filename, buffer):
        assert actual_model is model and buffer is None
        Path(filename).write_bytes(b"synthetic-compiled-model")

    def legacy_export(*args):
        raise AssertionError("Legacy XML export must not be used for MjSpec models")

    api.mj_saveModel = save_binary
    api.mj_saveLastXML = legacy_export
    monkeypatch.setitem(sys.modules, "mujoco", api)
    return simulator, api


def test_mujoco_audit_exports_runtime_binary_and_scene_spec_without_legacy_loader(tmp_path, monkeypatch):
    from sim2sim.common import file_digest
    from sim2sim.worker import save_mujoco_model

    simulator, _ = model_export_fixture(monkeypatch)
    metadata = save_mujoco_model(simulator, tmp_path)
    binary, xml = tmp_path / metadata["binary"], tmp_path / metadata["xml"]
    assert binary.read_bytes() == b"synthetic-compiled-model"
    assert xml.read_text() == '<mujoco model="synthetic"/>'
    assert metadata["binary_sha256"] == file_digest(binary)
    assert metadata["xml_sha256"] == file_digest(xml)
    assert metadata["binary_source"] == "runtime MjModel"
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("failure", ["binary_error", "missing_binary", "empty_binary", "empty_xml"])
def test_mujoco_audit_export_reports_incomplete_artifacts(tmp_path, monkeypatch, failure):
    from sim2sim.worker import save_mujoco_model

    simulator, api = model_export_fixture(monkeypatch)
    if failure == "binary_error":
        def fail(*args):
            raise OSError("Synthetic disk failure")
        api.mj_saveModel = fail
    elif failure == "missing_binary":
        api.mj_saveModel = lambda *args: None
    elif failure == "empty_binary":
        api.mj_saveModel = lambda model, filename, buffer: Path(filename).write_bytes(b"")
    else:
        simulator.scene_manager.world_spec.to_xml = lambda: ""
    with pytest.raises((OSError, ValueError)):
        save_mujoco_model(simulator, tmp_path)
