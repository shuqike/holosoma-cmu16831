"""Select and package existing pre-budget checkpoints, without importing Torch."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from sim2sim.common import REPO, atomic_json, digest, file_digest, load_protocol, read_json


def prepare(input_root, output, protocol):
    input_root, output = Path(input_root), Path(output)
    entries = []
    for simulator in protocol["source_simulators"]:
        bucket = input_root / simulator / "budget_1800s"
        selected = read_json(bucket / "comparison/selected_runs.json")["runs"]
        expected = {(method, seed) for method in protocol["methods"] for seed in protocol["training_seeds"]}
        indexed = {(run["variant"], int(run["seed"])): run for run in selected}
        if set(indexed) != expected or len(indexed) != len(selected):
            raise ValueError("Missing, extra, or duplicate training runs in " + str(bucket))
        for method, seed in sorted(expected):
            run = indexed[method, seed]
            directory = bucket / Path(run["path"]).name
            metadata = read_json(directory / "run.json")
            if metadata.get("status") != "finished" or metadata.get("return_code") != 0:
                raise ValueError("Training run did not finish: " + str(directory))
            configs = list(directory.glob("training/**/holosoma_config.yaml"))
            if len(configs) != 1:
                raise ValueError("Expected exactly one saved training config: " + str(directory))
            training = configs[0].parent
            timing = read_json(training / "timestamps.json")
            needed_steps = {int(r["step"]) for r in timing["pre_target_records"]}
            observations = {}
            with (training / "observations.jsonl").open() as stream:
                for line in stream:
                    row = json.loads(line)
                    if int(row["step"]) in needed_steps and "Train/num_samples" in row.get("scalars", {}):
                        observations[int(row["step"])] = {
                            "step": int(row["step"]), "elapsed_wall_time_s": row["elapsed_wall_time_s"],
                            "environment_transitions": int(row["scalars"]["Train/num_samples"]),
                        }
            for milestone in protocol["milestones_s"]:
                captures = [r for r in timing["pre_target_records"] if r["requested_elapsed_s"] == milestone]
                if len(captures) != 1:
                    raise ValueError("Missing or duplicate pre-target capture")
                capture = captures[0]
                elapsed = float(capture["checkpoint_elapsed_wall_time_s"])
                if not capture["checkpoint_within_requested_time"] or not milestone - 15 <= elapsed <= milestone:
                    raise ValueError("Checkpoint is not sufficiently close to, and before, the deadline")
                key = f"{simulator}_{method}_seed{seed}_{milestone}s"
                destination = output / "checkpoints" / key
                destination.mkdir(parents=True, exist_ok=True)
                for source, name in [(training / capture["checkpoint"], "model.pt"),
                                     (training / capture["onnx"], "model.onnx"), (configs[0], "training.yaml")]:
                    target = destination / name
                    checksum = file_digest(source)
                    if not target.exists() or file_digest(target) != checksum:
                        shutil.copy2(source, target)
                evidence = observations.get(int(capture["step"]))
                samples = capture.get("environment_transitions")
                if samples is None:
                    if evidence is None:
                        raise ValueError("No verified transition count at the selected checkpoint")
                    samples = evidence["environment_transitions"]
                if evidence and samples != evidence["environment_transitions"]:
                    raise ValueError("Capture and logger transition counts disagree")
                atomic_json(destination / "capture.json", {"capture": capture, "run": metadata, "sample_count_evidence": evidence})
                entries.append({
                    "key": key, "source_simulator": simulator, "method": method, "training_seed": seed,
                    "milestone_s": milestone, "actual_capture_s": elapsed,
                    "environment_transitions": int(samples),
                    "transition_count_source": "capture metadata" if capture.get("environment_transitions") else "same-step Train/num_samples log",
                    "global_step": int(capture["step"]), "training_revision": metadata["revision"],
                    "checkpoint": str((destination / "model.pt").relative_to(output)),
                    "checkpoint_sha256": file_digest(destination / "model.pt"),
                    "onnx": str((destination / "model.onnx").relative_to(output)),
                    "onnx_sha256": file_digest(destination / "model.onnx"),
                    "config": str((destination / "training.yaml").relative_to(output)),
                    "config_sha256": file_digest(destination / "training.yaml"),
                })
    manifest = {"version": "sim2sim-inputs-v1", "protocol": protocol, "checkpoints": entries}
    manifest["identity"] = digest(manifest)
    atomic_json(output / "manifest.json", manifest)
    print(f"Prepared {len(entries)} checkpoints: {output.resolve() / 'manifest.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=REPO / "aws-results")
    parser.add_argument("--output", type=Path, default=REPO / "sim2sim-inputs")
    args = parser.parse_args()
    prepare(args.input, args.output, load_protocol())


if __name__ == "__main__":
    main()
