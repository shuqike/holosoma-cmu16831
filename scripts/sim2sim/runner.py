"""Resumable, single-GPU frozen-policy evaluation with verified case publication."""
from __future__ import annotations

import argparse
import fcntl
import os
import signal
import subprocess
import time
from pathlib import Path

from sim2sim.common import (
    REPO, atomic_json, capture, digest, evaluation_inventory, file_digest, load_protocol,
    read_json, source_inventory, timestamp, verified_case,
)


def collected(job_dir, fingerprint, protocol):
    records = {case["name"]: {} for case in protocol["cases"]}
    invalid = []
    initial_hashes = {}
    for attempt in sorted((job_dir / "attempts").glob("*")):
        for case in protocol["cases"]:
            path = attempt / "cases" / (case["name"] + ".json")
            if not path.exists():
                continue
            try:
                rows = verified_case(path, fingerprint, case["name"], protocol)
            except (ValueError, KeyError, TypeError, OSError) as error:
                invalid.append({"path": str(path), "error": str(error)})
                continue
            initial_hash = read_json(path)["initial_conditions_sha256"]
            previous_hash = initial_hashes.setdefault(case["name"], initial_hash)
            if previous_hash != initial_hash:
                raise ValueError("Initial conditions differ between resumed case batches: " + str(path))
            for original_row in rows:
                row = {**original_row, "initial_conditions_sha256": initial_hash}
                previous = records[case["name"]].get(row["trial_id"])
                if previous is not None and previous != row:
                    raise ValueError("Conflicting verified episode records: " + str(path))
                records[case["name"]][row["trial_id"]] = row
    return records, invalid


def missing_trials(records, count):
    return {name: [i for i in range(count) if i not in rows] for name, rows in records.items()}


def phase_entries(manifest, stage):
    entries = manifest["checkpoints"]
    if stage == "pilot":
        entries = [e for e in entries if e["training_seed"] == 1 and e["milestone_s"] == 900]
    # Alternate methods by training seed; run source-simulator controls before transfer.
    result = [(entry, target) for entry in entries for target in manifest["protocol"]["target_simulators"]]
    result.sort(key=lambda pair: (
        pair[0]["source_simulator"] != pair[1], pair[0]["source_simulator"], pair[0]["milestone_s"],
        pair[0]["training_seed"], (pair[0]["method"] == "sem") != (pair[0]["training_seed"] % 2 == 0), pair[1],
    ))
    return result


def job_description(entry, target, study):
    identity = {"checkpoint": entry, "target_simulator": target,
                "study_identity": study["identity"]}
    return {**identity, "fingerprint": digest(identity)}


def job_location(study_dir, entry, target):
    return study_dir / "jobs" / (entry["key"] + "_to_" + target)


def inspect_phase(study_dir, study, manifest, stage, publish=True):
    count = 8 if stage == "pilot" else manifest["protocol"]["episodes_per_case"]
    statuses = []
    for entry, target in phase_entries(manifest, stage):
        job = job_description(entry, target, study)
        directory = job_location(study_dir, entry, target)
        records, invalid = collected(directory, job["fingerprint"], manifest["protocol"])
        missing = missing_trials(records, count)
        previous = read_json(directory / "status.json") if (directory / "status.json").exists() else {}
        status = "complete" if not any(missing.values()) else previous.get("status", "pending")
        if status == "complete" and any(missing.values()):
            status = "incomplete"
        statuses.append({"job": directory.name, "status": status,
                         "completed_episodes": sum(count - len(ids) for ids in missing.values()),
                         "required_episodes": count * len(missing), "invalid_artifacts": invalid})
    if publish:
        atomic_json(study_dir / (stage + "_status.json"), {"stage": stage, "updated_unix_s": time.time(), "jobs": statuses})
    return statuses


def stop_process(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def run_phase(args, study_dir, study, manifest, interpreters, lock_fd, stage):
    protocol = manifest["protocol"]
    count = 8 if stage == "pilot" else protocol["episodes_per_case"]
    for entry, target in phase_entries(manifest, stage):
        job = job_description(entry, target, study)
        directory = job_location(study_dir, entry, target)
        directory.mkdir(parents=True, exist_ok=True)
        records, invalid = collected(directory, job["fingerprint"], protocol)
        missing = missing_trials(records, count)
        if not any(missing.values()):
            print(f"SKIP [{stage}] {directory.name}: verified episodes already complete", flush=True)
            continue
        # Do not interpret a transfer failure before the matching source control can run.
        if target != entry["source_simulator"]:
            control_dir = job_location(study_dir, entry, entry["source_simulator"])
            control = job_description(entry, entry["source_simulator"], study)
            control_records, _ = collected(control_dir, control["fingerprint"], protocol)
            if any(missing_trials(control_records, count).values()):
                raise RuntimeError("Source-simulator control is incomplete: " + str(control_dir))
        attempt = directory / "attempts" / timestamp()
        attempt.mkdir(parents=True)
        request = {**job, "protocol": protocol, "input_root": str(args.manifest.resolve().parent),
                   "attempt_dir": str(attempt.resolve()), "missing": missing,
                   "reference_config": manifest["checkpoints"][0]["config"]}
        atomic_json(attempt / "request.json", request)
        atomic_json(directory / "job.json", job)
        command = [str(interpreters[target]), "-u", str(REPO / "scripts/sim2sim/worker.py"),
                   "--request", str(attempt.resolve() / "request.json")]
        state = {"status": "running", "stage": stage, "fingerprint": job["fingerprint"],
                 "started_unix_s": time.time(), "command": command, "attempt": str(attempt),
                 "requested_episodes": sum(map(len, missing.values())), "invalid_artifacts": invalid}
        atomic_json(attempt / "run.json", state)
        atomic_json(directory / "status.json", state)
        environment = os.environ.copy()
        environment.update(PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1", CUDA_VISIBLE_DEVICES="0",
                           MUJOCO_GL="egl", OMP_NUM_THREADS="4")
        interpreter_bin = interpreters[target].absolute().parent
        environment["PATH"] = str(interpreter_bin) + os.pathsep + environment.get("PATH", os.defpath)
        environment["CONDA_PREFIX"] = str(interpreter_bin.parent)
        library = str(interpreter_bin.parent / "lib")
        environment["LD_LIBRARY_PATH"] = library + ":" + environment.get("LD_LIBRARY_PATH", "")
        environment["WARP_CACHE_PATH"] = str(args.output_root.resolve() / ".cache/warp")
        environment["PYTHONPATH"] = str(REPO / "src/holosoma") + os.pathsep + environment.get("PYTHONPATH", "")
        atomic_json(attempt / "environment.json", {k: environment[k] for k in (
            "CUDA_VISIBLE_DEVICES", "MUJOCO_GL", "OMP_NUM_THREADS", "LD_LIBRARY_PATH", "WARP_CACHE_PATH", "PYTHONPATH",
            "PATH", "CONDA_PREFIX",
        )})
        print(f"START [{stage}] {directory.name}; log={attempt / 'console.log'}", flush=True)
        process = None
        started = time.monotonic()
        try:
            with (attempt / "console.log").open("w") as log:
                process = subprocess.Popen(command, cwd=REPO, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True, pass_fds=(lock_fd,))
                state["pid"] = process.pid
                atomic_json(attempt / "run.json", state)
                try:
                    returncode = process.wait(timeout=args.job_timeout_seconds)
                except subprocess.TimeoutExpired:
                    stop_process(process)
                    state["error"] = "job timeout"
                    returncode = 124
            records, invalid = collected(directory, job["fingerprint"], protocol)
            remaining = missing_trials(records, count)
            marker_path = attempt / "worker_result.json"
            marker = read_json(marker_path) if marker_path.exists() else {}
            complete = not any(remaining.values())
            clean_exit = returncode == 0 and marker == {"status": "success", "fingerprint": job["fingerprint"]}
            state.update(status="complete" if complete and clean_exit else "failed", returncode=returncode,
                         missing=remaining, invalid_artifacts=invalid)
        except KeyboardInterrupt:
            if process is not None:
                stop_process(process)
            state.update(status="interrupted", returncode=130)
            raise
        except Exception as error:
            if process is not None:
                stop_process(process)
            state.update(status="failed", error=repr(error), returncode=1)
        finally:
            state.update(finished_unix_s=time.time(), duration_s=time.monotonic() - started)
            atomic_json(attempt / "run.json", state)
            atomic_json(directory / "status.json", state)
            inspect_phase(study_dir, study, manifest, stage)
        print(f"{state['status'].upper()} {directory.name}", flush=True)
        if state["status"] != "complete":
            print(f"Inspect {attempt / 'console.log'} and rerun the same command to resume.", flush=True)
            return False
    statuses = inspect_phase(study_dir, study, manifest, stage)
    return all(s["status"] == "complete" for s in statuses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--status", action="store_true", help="Inspect published data without loading a simulator")
    parser.add_argument("--manifest", type=Path, default=REPO / "sim2sim-inputs/manifest.json")
    parser.add_argument("--output-root", type=Path, default=REPO / "logs/sim2sim")
    parser.add_argument("--gym-python", type=Path)
    parser.add_argument("--mujoco-python", type=Path)
    parser.add_argument("--job-timeout-seconds", type=float, default=1800)
    args = parser.parse_args()
    if args.job_timeout_seconds <= 0:
        parser.error("Job timeout must be positive")
    if args.status:
        study_dir = args.output_root / read_json(args.output_root / "latest.json")["study"]
        study, recorded_manifest = read_json(study_dir / "study.json"), read_json(study_dir / "manifest.json")
        print("Recorded study:", study_dir.resolve())
        for status in inspect_phase(study_dir, study, recorded_manifest, args.stage, publish=False):
            print(f"{status['status']:12} {status['completed_episodes']:4}/{status['required_episodes']} {status['job']}")
        return
    manifest = read_json(args.manifest)
    original = {k: v for k, v in manifest.items() if k != "identity"}
    if digest(original) != manifest["identity"] or manifest["protocol"] != load_protocol():
        parser.error("Manifest identity/protocol mismatch; prepare inputs again")
    paths = read_json(REPO / "logs/sim2sim/setup/runtime_paths.json")
    interpreters = {"isaacgym": args.gym_python or Path(paths["isaacgym"]),
                    "mjwarp": args.mujoco_python or Path(paths["mjwarp"])}
    args.output_root.mkdir(parents=True, exist_ok=True)
    gpu_lock_root = REPO / "logs/sim2sim"
    gpu_lock_root.mkdir(parents=True, exist_ok=True)
    with (gpu_lock_root / ".gpu.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another sim2sim controller or worker holds the GPU lock")
        runtime = {}
        for target, executable in interpreters.items():
            probe = capture([str(executable), str(REPO / "scripts/sim2sim/runtime_info.py"), "--target", target])
            if probe["returncode"] != 0:
                raise RuntimeError(probe["stderr"])
            import json
            runtime[target] = json.loads(probe["stdout"])
        inventory = source_inventory()
        identity = {"manifest_identity": manifest["identity"], "source_sha256": digest(evaluation_inventory(inventory)), "runtimes": runtime}
        study = {**identity, "identity": digest(identity), "protocol": manifest["protocol"]}
        study_dir = args.output_root / ("study_" + study["identity"][:16])
        study_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(study_dir / "study.json", study)
        atomic_json(study_dir / "manifest.json", manifest)
        atomic_json(study_dir / "source_inventory.json", inventory)
        import shutil
        for relative in inventory:
            if Path(relative).suffix in {".py", ".json"}:
                destination = study_dir / "source" / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.exists() or file_digest(destination) != inventory[relative]:
                    shutil.copy2(REPO / relative, destination)
        for path in (study_dir / "jobs").glob("*/attempts/*/run.json"):
            old = read_json(path)
            if old.get("status") == "running":
                # The inherited GPU lock rules out an old live worker here.
                old.update(status="interrupted", recovered_unix_s=time.time())
                atomic_json(path, old)
        atomic_json(study_dir / "git.json", {"revision": capture(["git", "rev-parse", "HEAD"], REPO),
                                             "diff": capture(["git", "diff", "HEAD"], REPO)})
        atomic_json(args.output_root / "latest.json", {"study": study_dir.name, "identity": study["identity"]})
        print("Study:", study_dir.resolve(), flush=True)
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        if args.stage == "full" and not run_phase(args, study_dir, study, manifest, interpreters, lock.fileno(), "pilot"):
            raise SystemExit(1)
        if not run_phase(args, study_dir, study, manifest, interpreters, lock.fileno(), args.stage):
            raise SystemExit(1)
        print(f"{args.stage.upper()} COMPLETE: {study_dir}", flush=True)


if __name__ == "__main__":
    main()
