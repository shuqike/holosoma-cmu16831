"""Protocol checks with fake clocks/files; no simulator, policies, or CUDA."""

import ast
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.sem_experiment_utils import (
    DEFAULT_ITERATIONS, PROTOCOL, checkpoint_timestamps, default_output_root,
    discover_results_root, recorded_simulator, timestamps,
)

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "timed_recorder", ROOT / "src/holosoma/holosoma/agents/fast_sac/timed_experiment.py"
)
recorder_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recorder_module)


def test_default_and_custom_schedules_include_end():
    assert timestamps(1800) == [900, 1800]
    assert timestamps(120) == [120]
    assert timestamps(1200, [900, 300, 600, 300]) == [300, 600, 900, 1200]
    assert timestamps(100000) == [900, 100000]


@pytest.mark.parametrize("budget, marks", [
    (0, None), (math.inf, None), (900, [901]), (900, [0]), (900, [math.nan]),
])
def test_invalid_schedules(budget, marks):
    with pytest.raises(ValueError):
        timestamps(budget, marks)


def test_results_directory_is_inferred_from_budget(tmp_path):
    expected = tmp_path / "budget_1800s"
    expected.mkdir()
    assert discover_results_root(tmp_path, 1800, [1, 2]) == expected


def custom_result(root, study, run, budget=1800, seed=1):
    path = root / study / run
    path.mkdir(parents=True)
    (path / "run.json").write_text(json.dumps(dict(
        budget_s=budget, seed=seed, variant="baseline", smoke_test=False, status="finished", return_code=0,
        simulator="Isaac Gym Preview 4")))
    return path


def test_custom_directory_is_discovered_without_an_input_argument(tmp_path):
    custom_result(tmp_path, "my_study", "attempt")
    assert discover_results_root(tmp_path, 1800, [1]) == tmp_path / "my_study"


def test_custom_directory_discovery_filters_budget_and_seeds(tmp_path):
    custom_result(tmp_path, "wrong_budget", "a", budget=900)
    custom_result(tmp_path, "wrong_seed", "b", seed=5)
    custom_result(tmp_path, "selected", "c")
    assert discover_results_root(tmp_path, 1800, [1]) == tmp_path / "selected"


def test_custom_directory_discovery_does_not_choose_between_studies(tmp_path):
    custom_result(tmp_path, "first", "a")
    custom_result(tmp_path, "second", "b")
    with pytest.raises(ValueError, match="Multiple custom studies"):
        discover_results_root(tmp_path, 1800, [1])
    assert discover_results_root(tmp_path, 1800, [1], ["a"]) == tmp_path / "second"


def test_missing_budget_does_not_fall_back_to_other_data(tmp_path):
    custom_result(tmp_path, "wrong_budget", "a", budget=900)
    with pytest.raises(ValueError, match="No matching results"):
        discover_results_root(tmp_path, 1800, [1])


def test_snapshot_clock_and_dense_window(tmp_path, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(recorder_module.time, "monotonic", lambda: clock[0])
    recorder = recorder_module.TimedExperimentRecorder(tmp_path, 1000, 1800, [900, 1800], 5)
    assert not recorder.should_log(894.99)
    assert recorder.should_log(895)
    recorder.observe(100, 899.9, {"Train/num_samples": 101 * 4096})
    calls = []

    def save(path):
        Path(path).write_bytes(b"checkpoint")
        calls.append(path)
        return {"elapsed_wall_time_s": clock[0] - 1000}

    def export(path):
        Path(path).write_bytes(b"onnx")
        clock[0] += 2  # Export delay is distinct from snapshot time.

    clock[0] = 1900.125
    assert recorder.capture_due(100, save, export)
    record = recorder.records[0]
    assert record["checkpoint_offset_s"] == pytest.approx(.125)
    assert not record["checkpoint_within_requested_time"]
    assert record["latest_observation"]["elapsed_wall_time_s"] == 899.9
    assert not recorder.capture_due(100, save, export)
    assert len(calls) == 1
    recorder.publish(finished=True)
    manifest = json.loads((tmp_path / "timestamps.json").read_text())
    assert manifest["unreached_timestamps_s"] == [1800]
    assert manifest["finished"]


def test_blocked_iteration_does_not_invent_intermediate_policies(tmp_path, monkeypatch):
    monkeypatch.setattr(recorder_module.time, "monotonic", lambda: 1000)
    recorder = recorder_module.TimedExperimentRecorder(tmp_path, 0, 1800, [300, 600, 900, 1800])
    recorder.observe(10, 1000, {"Train/num_samples": 40960})
    calls = []

    def save(path):
        calls.append(path)
        return {"elapsed_wall_time_s": 1000}

    recorder.capture_due(10, save, lambda path: None)
    assert len(calls) == 1
    assert [r["requested_elapsed_s"] for r in recorder.records] == [300, 600, 900]
    assert [r["checkpoint_offset_s"] for r in recorder.records] == [700, 400, 100]


def test_pre_target_snapshot_preserves_a_strictly_eligible_policy(tmp_path, monkeypatch):
    clock = [895.1]
    monkeypatch.setattr(recorder_module.time, "monotonic", lambda: clock[0])
    recorder = recorder_module.TimedExperimentRecorder(tmp_path, 0, 900, [900], 5)
    save = lambda path: {"elapsed_wall_time_s": clock[0]}
    assert recorder.capture_due(100, save, lambda path: None)
    assert not recorder.records
    assert recorder.pre_records[0]["checkpoint_within_requested_time"]
    assert not recorder.capture_due(101, save, lambda path: None)
    clock[0] = 900.1
    assert recorder.capture_due(102, save, lambda path: None)
    assert not recorder.records[0]["checkpoint_within_requested_time"]
    assert recorder.pre_records[0]["checkpoint"] != recorder.records[0]["checkpoint"]


def test_partial_diagnostic_does_not_hide_latest_complete_observation(tmp_path, monkeypatch):
    monkeypatch.setattr(recorder_module.time, "monotonic", lambda: 900.1)
    recorder = recorder_module.TimedExperimentRecorder(tmp_path, 0, 900, [900])
    recorder.observe(100, 899.5, {tag: 1.0 for tag in recorder.REQUIRED_SCALARS})
    recorder.observe(101, 900.1, {"Train/num_samples": 4096})
    recorder.capture_due(101, lambda path: {"elapsed_wall_time_s": 900.1}, lambda path: None)
    record = recorder.records[0]
    assert record["observation_available"]
    assert record["latest_observation"]["elapsed_wall_time_s"] == 900.1
    assert record["latest_complete_observation"]["elapsed_wall_time_s"] == 899.5


def test_scalar_objects_are_normalized_before_observation_and_manifest_writes(tmp_path, monkeypatch):
    class TensorScalar:
        def detach(self):
            return self

        def item(self):
            return 0.5

    monkeypatch.setattr(recorder_module.time, "monotonic", lambda: 900.1)
    recorder = recorder_module.TimedExperimentRecorder(tmp_path, 0, 900, [900])
    recorder.observe(100, 899.5, {tag: TensorScalar() for tag in recorder.REQUIRED_SCALARS})
    recorder.capture_due(100, lambda path: {"elapsed_wall_time_s": 900.1}, lambda path: None)
    observation = json.loads((tmp_path / "observations.jsonl").read_text())
    manifest = json.loads((tmp_path / "timestamps.json").read_text())
    assert observation["scalars"]["Train/mean_reward"] == 0.5
    assert manifest["records"][0]["latest_complete_observation"] == observation


@pytest.mark.parametrize("value", [math.nan, math.inf, object()])
def test_invalid_diagnostics_do_not_leave_partial_observations(tmp_path, value):
    recorder = recorder_module.TimedExperimentRecorder(tmp_path, 0, 900, [900])
    with pytest.raises((TypeError, ValueError), match="bad_metric"):
        recorder.observe(1, 1, {"bad_metric": value})
    assert not (tmp_path / "observations.jsonl").exists()
    assert recorder.latest is None


def batch_classifier(tmp_path, simulator="isaacgym", interval=60):
    # The batch stays a shell entry point. Load only its pure classification
    # functions, without executing its activation, process checks, or launches.
    text = (ROOT / "scripts/run_matched_sem_seeds.sh").read_text()
    source = text.split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    tree = ast.parse(source)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in ("argument", "classify")]
    context = dict(json=json, math=math, RESULTS=tmp_path, PROTOCOL=PROTOCOL,
                   MARKS=[900, 1800], TRAINING_SOURCE="same-source",
                   CHECKPOINT_MARKS=checkpoint_timestamps(1800, interval), recorded_simulator=recorded_simulator,
                   ARGS=SimpleNamespace(seconds=1800, iterations=DEFAULT_ITERATIONS,
                                        logging_interval=100, timestamp_window_seconds=5,
                                        simulator=simulator, checkpoint_interval_seconds=interval, save_interval=0))
    exec(compile(ast.Module(body=functions, type_ignores=[]), "batch-classifier", "exec"), context)
    return context["classify"]


def full_run(tmp_path):
    run = tmp_path / "attempt_baseline_seed1"
    train = run / "training/project/experiment"
    train.mkdir(parents=True)
    metadata = dict(seed=1, variant="baseline", smoke_test=False, budget_s=1800,
                    protocol=PROTOCOL, timestamps_s=[900, 1800], timestamp_window_s=5,
                    training_source_sha256="same-source", base_revision="9c238cf8",
                    simulator="Isaac Gym Preview 4", torch_compile_cache="cold", simulator_cache="shared",
                    checkpoint_interval_s=60, checkpoint_timestamps_s=checkpoint_timestamps(1800),
                    save_interval=0, warp_compile_cache="cold",
                    status="finished", return_code=0,
                    command=["exp:g1-29dof-fast-sac", "simulator:isaacgym",
                             "--training.num-envs", "4096", "--training.seed", "1",
                             "--terrain.terrain-term.scale-factor", "1.0",
                             "--algo.config.num-learning-iterations", str(DEFAULT_ITERATIONS),
                             "--algo.config.save-interval", "0",
                             "--algo.config.logging-interval", "100"])
    (run / "run.json").write_text(json.dumps(metadata))
    (train / "timing.json").write_text(json.dumps(dict(
        budget_s=1800.000000000001, training_elapsed_wall_time_s=1800.1, global_step=9999)))
    (train / "model_0009999.pt").write_bytes(b"pt")
    (train / "model_0009999.onnx").write_bytes(b"onnx")
    (train / "events.out.tfevents.test").write_bytes(b"x" * 100)
    records = [dict(requested_elapsed_s=t, observation_available=True,
                    checkpoint="model_0009999.pt", onnx="model_0009999.onnx") for t in (900, 1800)]
    (train / "timestamps.json").write_text(json.dumps(dict(
        finished=True, protocol=PROTOCOL, timestamps_s=[900, 1800], records=records,
        checkpoint_timestamps_s=checkpoint_timestamps(1800),
        checkpoint_records=[dict(requested_elapsed_s=t, environment_transitions=40960000,
                                 checkpoint="model_0009999.pt", onnx="model_0009999.onnx")
                            for t in checkpoint_timestamps(1800)])))
    return run, train, metadata


def test_batch_skips_complete_arbitrary_budget_with_roundoff(tmp_path):
    run, _, _ = full_run(tmp_path)
    complete, unfinished = batch_classifier(tmp_path)(1, "baseline")
    assert complete == [run.name]
    assert not unfinished


def test_batch_retries_missing_timestamp_or_final_artifact(tmp_path):
    _, train, _ = full_run(tmp_path)
    (train / "model_0009999.onnx").unlink()
    complete, unfinished = batch_classifier(tmp_path)(1, "baseline")
    assert not complete and unfinished


def test_batch_does_not_reuse_different_source_or_schedule(tmp_path):
    run, _, metadata = full_run(tmp_path)
    metadata["training_source_sha256"] = "different-source"
    (run / "run.json").write_text(json.dumps(metadata))
    assert batch_classifier(tmp_path)(1, "baseline") == ([], [])


def test_checkpoint_density_scales_with_duration_and_spacing():
    assert checkpoint_timestamps(900) == list(range(60, 901, 60))
    assert len(checkpoint_timestamps(1800)) == 30
    assert len(checkpoint_timestamps(900, 90)) == 10
    assert len(checkpoint_timestamps(900, 45)) == 20
    assert checkpoint_timestamps(125, 60) == [60, 120, 125]
    assert checkpoint_timestamps(30, 60) == [30]


@pytest.mark.parametrize("interval", [0, -1, math.nan, math.inf, 0.00001])
def test_invalid_or_excessive_checkpoint_schedule(interval):
    with pytest.raises(ValueError):
        checkpoint_timestamps(900, interval)


def test_simulator_paths_and_metadata_identity():
    assert default_output_root(1800, "mjwarp") == Path("logs/sem_experiments/mjwarp/budget_1800s")
    assert default_output_root(900, "isaacsim") == Path("logs/sem_experiments/isaacsim/budget_900s")
    assert recorded_simulator({"simulator": "Isaac Gym Preview 4"}) == "isaacgym"
    assert recorded_simulator({"simulator_key": "mjwarp"}) == "mjwarp"


def test_simulator_discovery_does_not_reuse_another_backend(tmp_path):
    (tmp_path / "budget_1800s").mkdir()
    with pytest.raises(ValueError, match="No matching results"):
        discover_results_root(tmp_path, 1800, [1], simulator="mjwarp")
    expected = tmp_path / "mjwarp/budget_1800s"
    expected.mkdir(parents=True)
    assert discover_results_root(tmp_path, 1800, [1], simulator="mjwarp") == expected
    assert discover_results_root(tmp_path, 1800, [1]) == tmp_path / "budget_1800s"


def test_custom_discovery_checks_simulator_metadata(tmp_path):
    path = custom_result(tmp_path, "warp_study", "a")
    record = json.loads((path / "run.json").read_text())
    record["simulator_key"] = "mjwarp"
    (path / "run.json").write_text(json.dumps(record))
    assert discover_results_root(tmp_path, 1800, [1], simulator="mjwarp") == path.parent
    with pytest.raises(ValueError, match="No matching results"):
        discover_results_root(tmp_path, 1800, [1], simulator="isaacgym")


def test_regular_captures_record_counts_and_share_boundary_artifacts(tmp_path, monkeypatch):
    clock = [60.1]
    monkeypatch.setattr(recorder_module.time, "monotonic", lambda: clock[0])
    recorder = recorder_module.TimedExperimentRecorder(
        tmp_path, 0, 900, [900], checkpoint_marks=checkpoint_timestamps(900))
    calls = []

    def save(path):
        calls.append(path)
        return dict(elapsed_wall_time_s=clock[0], environment_transitions=123456)

    assert recorder.capture_due(100, save, lambda path: None)
    assert recorder.checkpoint_records[0]["requested_elapsed_s"] == 60
    assert recorder.checkpoint_records[0]["environment_transitions"] == 123456
    assert not recorder.capture_due(101, save, lambda path: None)
    clock[0] = 900.1
    assert recorder.capture_due(200, save, lambda path: None)
    assert len(calls) == 2  # Missing targets share the actually available policy.
    assert recorder.records[0]["checkpoint"] == recorder.checkpoint_records[-1]["checkpoint"]
    assert not recorder.checkpoint_records[-1]["within_wall_clock_budget"]
    recorder.publish(finished=True)
    manifest = json.loads((tmp_path / "timestamps.json").read_text())
    assert manifest["unreached_checkpoint_timestamps_s"] == []
    assert manifest["unique_scheduled_checkpoints"] == 2


def test_regular_cadence_produces_fifteen_distinct_policies(tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(recorder_module.time, "monotonic", lambda: clock[0])
    recorder = recorder_module.TimedExperimentRecorder(
        tmp_path, 0, 900, [900], checkpoint_marks=checkpoint_timestamps(900))
    calls = []
    for index, target in enumerate(checkpoint_timestamps(900), 1):
        clock[0] = target + .01
        def save(path):
            calls.append(path)
            return dict(elapsed_wall_time_s=clock[0], environment_transitions=index * 4096)
        recorder.capture_due(index, save, lambda path: None)
    assert len(calls) == 15
    assert len(set(calls)) == 15
    assert recorder.records[0]["checkpoint"] == recorder.checkpoint_records[-1]["checkpoint"]


def test_batch_rejects_other_backend_or_checkpoint_cadence(tmp_path):
    full_run(tmp_path)
    assert batch_classifier(tmp_path, simulator="mjwarp")(1, "baseline") == ([], [])
    assert batch_classifier(tmp_path, interval=90)(1, "baseline") == ([], [])


def test_batch_retries_missing_scheduled_checkpoint(tmp_path):
    _, train, _ = full_run(tmp_path)
    manifest_path = train / "timestamps.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["checkpoint_records"].pop(0)
    manifest_path.write_text(json.dumps(manifest))
    complete, unfinished = batch_classifier(tmp_path)(1, "baseline")
    assert not complete and unfinished


def test_batch_accepts_mjwarp_with_matching_provenance(tmp_path):
    run, _, metadata = full_run(tmp_path)
    metadata.update(simulator_key="mjwarp", simulator="MuJoCo Warp")
    metadata["command"][1] = "simulator:mjwarp"
    (run / "run.json").write_text(json.dumps(metadata))
    complete, unfinished = batch_classifier(tmp_path, simulator="mjwarp")(1, "baseline")
    assert complete == [run.name] and not unfinished


@pytest.mark.parametrize("simulator,label", [
    ("isaacgym", "Isaac Gym Preview 4"), ("isaacsim", "Isaac Sim"), ("mjwarp", "MuJoCo Warp"),
])
def test_launcher_passes_backend_schedule_and_isolated_caches(tmp_path, monkeypatch, simulator, label):
    import sys
    from scripts import run_sem_experiment as launcher

    launched = []
    def run(command, **kwargs):
        output = "9c238cf8\n" if kwargs.get("text") else b"source snapshot"
        return SimpleNamespace(returncode=0, stdout=output, stderr="")
    def popen(command, **kwargs):
        launched.append((command, kwargs["env"]))
        return SimpleNamespace(wait=lambda: 0)
    monkeypatch.setattr(launcher.subprocess, "run", run)
    monkeypatch.setattr(launcher.subprocess, "Popen", popen)
    monkeypatch.setattr(launcher.importlib.metadata, "version", lambda name: "test-version")
    monkeypatch.setattr(sys, "argv", ["run_sem_experiment.py", "--simulator", simulator,
                                    "--seconds", "125", "--output-root", str(tmp_path)])
    assert launcher.main() == 0
    path = next(tmp_path.glob("*/run.json"))
    metadata = json.loads(path.read_text())
    assert metadata["simulator_key"] == simulator and metadata["simulator"] == label
    assert metadata["checkpoint_timestamps_s"] == [60, 120, 125]
    assert metadata["save_interval"] == 0
    command, env = launched[0]
    assert "simulator:" + simulator in command
    assert command[command.index("--algo.config.save-interval") + 1] == "0"
    assert json.loads(env["HOLOSOMA_CHECKPOINT_TIMESTAMPS_SECONDS"]) == [60, 120, 125]
    assert env["WARP_CACHE_PATH"] == str(path.parent / ".cache/warp")
    assert metadata["package_versions"]["torch"] == "test-version"
