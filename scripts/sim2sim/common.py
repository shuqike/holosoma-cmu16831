"""Portable protocol, provenance, and publication helpers (Python 3.8+)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = Path(__file__).with_name("protocol.json")
METRICS = (
    "fall_fraction", "duration_s", "linear_tracking_score", "yaw_tracking_score",
    "planar_velocity_rmse_mps", "yaw_velocity_rmse_radps", "episode_return",
)


def read_json(path):
    with Path(path).open() as stream:
        return json.load(stream)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def timestamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")


def load_protocol(path=PROTOCOL_PATH):
    protocol = read_json(path)
    if protocol.get("coordinate_adapter") != "source-aware-angular-v1":
        raise ValueError("Unsupported or missing coordinate adapter version")
    n = protocol["episodes_per_case"]
    if n < 8 or protocol["parallel_envs"] != n:
        raise ValueError("Use at least eight trials and one fixed simulator slot per trial")
    dt = protocol["physics_dt"] * protocol["control_decimation"]
    steps = protocol["episode_seconds"] / dt
    if dt <= 0 or steps < 1 or not math.isclose(steps, round(steps)):
        raise ValueError("Episode duration must be an integer multiple of the control period")
    names = [case["name"] for case in protocol["cases"]]
    if len(names) != len(set(names)) or not names:
        raise ValueError("Case names must be unique")
    for name in names:
        if not name.replace("_", "").isalnum():
            raise ValueError("Case names must be safe directory names")
    if not 0 < protocol["maximum_tilt_deg"] < 180 or protocol["minimum_height_m"] <= 0:
        raise ValueError("Invalid fall criterion")
    return protocol


def trial_conditions(protocol, case_name, joint_names):
    """Common random numbers, independent of policy/source/target/training seed."""
    bounds = protocol["initial_conditions"]
    trials = []
    for trial_id in range(protocol["episodes_per_case"]):
        seed = int(digest([protocol["evaluation_seed"], case_name, trial_id])[:16], 16)
        rng = random.Random(seed)
        uniform = lambda bound: rng.uniform(-bound, bound)
        trials.append({
            "trial_id": trial_id,
            "joint_offsets": {name: uniform(bounds["joint_offset_rad"]) for name in joint_names},
            "rpy": [math.radians(uniform(bounds["roll_pitch_deg"])),
                    math.radians(uniform(bounds["roll_pitch_deg"])), math.radians(uniform(bounds["yaw_deg"]))],
            "linear_velocity": [uniform(bounds["linear_velocity_mps"]) for _ in range(3)],
            "angular_velocity": [uniform(bounds["angular_velocity_radps"]) for _ in range(3)],
            "gait_phase": uniform(bounds["gait_phase_rad"]),
        })
    return trials


def capture(command, cwd=None):
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)
    return {"command": command, "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


def source_inventory(repo=REPO):
    """Hash executable source and robot assets, excluding outputs and bytecode."""
    roots = [repo / "src/holosoma/holosoma", repo / "scripts/sim2sim"]
    files = []
    for root in roots:
        for path in root.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and not any(part.startswith("converted") for part in path.parts) and (
                path.suffix in {".py", ".json"} or "data/robots" in path.as_posix()
            ):
                files.append(path)
    return {str(path.relative_to(repo)): file_digest(path) for path in sorted(files)}


def evaluation_inventory(inventory):
    """Analysis/controller-only edits must not force new simulator rollouts."""
    runtime_scripts = {
        "scripts/sim2sim/worker.py", "scripts/sim2sim/common.py", "scripts/sim2sim/protocol.json",
    }
    return {path: checksum for path, checksum in inventory.items()
            if path.startswith("src/holosoma/holosoma/") or path in runtime_scripts}


def verified_case(path, fingerprint, case_name, protocol):
    """Only published, frozen, finite, structurally valid cases can be reused."""
    result = read_json(path)
    if result.get("fingerprint") != fingerprint or result.get("case") != case_name:
        raise ValueError("Case identity does not match this job")
    if result.get("coordinate_adapter") != protocol["coordinate_adapter"]:
        raise ValueError("Published case uses a different coordinate adapter")
    records = result["episodes"]
    if not records or result.get("records_sha256") != digest(records):
        raise ValueError("Empty or corrupt episode records")
    if result.get("frozen_before") != result.get("frozen_after") or not result.get("frozen_before"):
        raise ValueError("Actor or normalization changed during evaluation")
    expected_command = next(c["command"] for c in protocol["cases"] if c["name"] == case_name)
    if result.get("command") != expected_command or result.get("parallel_envs") != protocol["parallel_envs"]:
        raise ValueError("Case protocol mismatch")
    if not result.get("initial_conditions_sha256"):
        raise ValueError("Missing initial-condition fingerprint")
    ids = set()
    for record in records:
        trial = record["trial_id"]
        if type(trial) is not int or trial not in range(protocol["episodes_per_case"]) or trial in ids:
            raise ValueError("Invalid or duplicate trial")
        ids.add(trial)
        if record["case"] != case_name or record["end_reason"] not in {"fall", "timeout"}:
            raise ValueError("Invalid episode identity or end reason")
        if record["fall_fraction"] != int(record["end_reason"] == "fall"):
            raise ValueError("Fall indicator does not match the end reason")
        for key in METRICS:
            if not math.isfinite(record[key]):
                raise ValueError("Nonfinite metric: " + key)
        dt = protocol["physics_dt"] * protocol["control_decimation"]
        if not 0 < record["duration_s"] <= protocol["episode_seconds"] + 1e-6:
            raise ValueError("Invalid episode duration")
        if not math.isclose(record["duration_s"], record["steps"] * dt, abs_tol=1e-6):
            raise ValueError("Episode time and step count disagree")
        if record["end_reason"] == "timeout":
            # Simulator timesteps can originate as float32. A complete 1,000-step
            # rollout may therefore report 19.99999955 s instead of exactly 20 s.
            # Require the full integer horizon as well as agreement within 1 us.
            horizon_steps = round(protocol["episode_seconds"] / dt)
            if record["steps"] != horizon_steps or not math.isclose(
                record["duration_s"], protocol["episode_seconds"], rel_tol=0.0, abs_tol=1e-6,
            ):
                raise ValueError("Premature timeout")
        maximum = record["duration_s"] / protocol["episode_seconds"]
        if not all(0 <= record[key] <= maximum + 1e-6 for key in ("linear_tracking_score", "yaw_tracking_score")):
            raise ValueError("Tracking scores must be normalized to the full horizon")
    return records
