"""Episode-first, training-seed-level summaries and paired transfer comparisons."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from sim2sim.common import METRICS, REPO, atomic_json, file_digest, read_json
from sim2sim.runner import collected, job_description, job_location, phase_entries

LABELS = {
    "linear_tracking_score": "Linear tracking score (higher is better)",
    "yaw_tracking_score": "Yaw tracking score (higher is better)",
    "fall_fraction": "Fall fraction (lower is better)",
    "duration_s": "Episode duration (s)",
    "planar_velocity_rmse_mps": "Planar velocity RMSE (m/s)",
    "yaw_velocity_rmse_radps": "Yaw-rate RMSE (rad/s)",
}


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def estimate(values):
    import numpy as np
    data = np.asarray(values, dtype=float)
    if not np.isfinite(data).all() or not len(data):
        raise ValueError("Cannot summarize empty/nonfinite data")
    mean = float(data.mean())
    if len(data) < 2:
        return mean, None, None
    # Resample independent trained policies, never their correlated episodes.
    indices = np.random.default_rng(0).integers(0, len(data), (2000, len(data)))
    low, high = np.quantile(data[indices].mean(axis=1), [0.025, 0.975])
    return mean, float(low), float(high)


def summarize(seed_rows, stage, protocol):
    groups = defaultdict(list)
    for row in seed_rows:
        group = (row["source_simulator"], row["target_simulator"], row["milestone_s"], row["method"], row["case"])
        groups[group].append(row)
    summary = []
    for (source, target, mark, method, case), rows in sorted(groups.items()):
        for metric in METRICS:
            mean, low, high = estimate([r[metric] for r in rows])
            summary.append({"source_simulator": source, "target_simulator": target, "milestone_s": mark,
                            "method": method, "case": case, "metric": metric, "n_training_seeds": len(rows),
                            "mean": mean, "ci_low": low, "ci_high": high})
    paired = []
    grouped = defaultdict(dict)
    for row in seed_rows:
        key = (row["source_simulator"], row["target_simulator"], row["milestone_s"], row["case"], row["training_seed"])
        grouped[key][row["method"]] = row
    differences = defaultdict(list)
    for (source, target, mark, case, seed), methods in grouped.items():
        if set(methods) != set(protocol["methods"]):
            raise ValueError("A method pair is incomplete")
        for metric in METRICS:
            differences[(source, target, mark, case, metric)].append(methods["sem"][metric] - methods["baseline"][metric])
    for (source, target, mark, case, metric), values in sorted(differences.items()):
        mean, low, high = estimate(values)
        paired.append({"source_simulator": source, "target_simulator": target, "milestone_s": mark,
                       "case": case, "metric": metric, "n_training_seeds": len(values),
                       "sem_minus_baseline": mean, "ci_low": low, "ci_high": high})
    return summary, paired


def transfer_differences(seed_rows, protocol):
    indexed = {(r["source_simulator"], r["target_simulator"], r["milestone_s"],
                r["method"], r["case"], r["training_seed"]): r for r in seed_rows}
    gaps, interactions = [], []
    for source in protocol["source_simulators"]:
        target = next(t for t in protocol["target_simulators"] if t != source)
        marks = sorted({r["milestone_s"] for r in seed_rows if r["source_simulator"] == source})
        for mark in marks:
            for case in [c["name"] for c in protocol["cases"]] + ["overall"]:
                seeds = sorted({r["training_seed"] for r in seed_rows if r["source_simulator"] == source and r["milestone_s"] == mark})
                for metric in METRICS:
                    method_gaps = {}
                    for method in protocol["methods"]:
                        values = []
                        for seed in seeds:
                            cross = indexed[(source, target, mark, method, case, seed)][metric]
                            control = indexed[(source, source, mark, method, case, seed)][metric]
                            values.append(cross - control)
                        method_gaps[method] = values
                        mean, low, high = estimate(values)
                        gaps.append({"source_simulator": source, "target_simulator": target, "milestone_s": mark,
                                     "method": method, "case": case, "metric": metric, "n_training_seeds": len(values),
                                     "cross_minus_source": mean, "ci_low": low, "ci_high": high})
                    values = [s - b for s, b in zip(method_gaps["sem"], method_gaps["baseline"])]
                    mean, low, high = estimate(values)
                    interactions.append({"source_simulator": source, "target_simulator": target, "milestone_s": mark,
                                         "case": case, "metric": metric, "n_training_seeds": len(values),
                                         "sem_transfer_change_minus_baseline_transfer_change": mean,
                                         "ci_low": low, "ci_high": high})
    return gaps, interactions


def plots(output, summary, stage):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    lookup = {(r["milestone_s"], r["source_simulator"], r["target_simulator"], r["method"], r["metric"]): r
              for r in summary if r["case"] == "overall"}
    directions = [("isaacgym", "isaacgym"), ("isaacgym", "mjwarp"), ("mjwarp", "mjwarp"), ("mjwarp", "isaacgym")]
    for mark in sorted({r["milestone_s"] for r in summary}):
        figure, axes = plt.subplots(2, 3, figsize=(12, 6.6), constrained_layout=True)
        for axis, metric in zip(axes.flat, LABELS):
            for offset, method, color in [(-0.18, "baseline", "#456588"), (0.18, "sem", "#007b72")]:
                rows = [lookup[(mark, source, target, method, metric)] for source, target in directions]
                means = [r["mean"] for r in rows]
                errors = [[0 if r["ci_low"] is None else r["mean"] - r["ci_low"] for r in rows],
                          [0 if r["ci_high"] is None else r["ci_high"] - r["mean"] for r in rows]]
                axis.bar(np.arange(4) + offset, means, width=0.34, yerr=errors, capsize=3,
                         color=color, label="FastSAC" if method == "baseline" else "FastSAC+SEM")
            axis.set_xticks(range(4), ["I→I", "I→M", "M→M", "M→I"])
            axis.set_title(LABELS[metric], fontsize=10)
            axis.grid(axis="y", alpha=0.2)
            axis.set_axisbelow(True)
        axes.flat[0].legend(fontsize=8)
        uncertainty = "5 training seeds; 95% seed-bootstrap intervals" if stage == "full" else "Pilot: one training seed; no uncertainty interval"
        figure.suptitle(f"Frozen checkpoints before {mark // 60} min (startup-inclusive)\nI: Isaac Gym, M: MuJoCo Warp; arrows: training → evaluation; {uncertainty}", fontsize=10)
        figure.savefig(output / f"comparison_{mark}s.png", dpi=200)
        figure.savefig(output / f"comparison_{mark}s.pdf")
        plt.close(figure)


def analyze(root, stage):
    root = Path(root)
    study_dir = root if (root / "study.json").exists() else root / read_json(root / "latest.json")["study"]
    study, manifest = read_json(study_dir / "study.json"), read_json(study_dir / "manifest.json")
    protocol = manifest["protocol"]
    count = 8 if stage == "pilot" else protocol["episodes_per_case"]
    output = study_dir / "analysis" / stage
    output.mkdir(parents=True, exist_ok=True)
    episode_rows, seed_rows, incomplete = [], [], []
    for entry, target in phase_entries(manifest, stage):
        job = job_description(entry, target, study)
        directory = job_location(study_dir, entry, target)
        records, invalid = collected(directory, job["fingerprint"], protocol)
        missing = {name: [i for i in range(count) if i not in values] for name, values in records.items()}
        if any(missing.values()):
            incomplete.append({"job": directory.name, "missing": missing, "invalid_artifacts": invalid})
            continue
        meta = {k: entry[k] for k in ["source_simulator", "method", "training_seed", "milestone_s", "actual_capture_s", "environment_transitions", "checkpoint_sha256"]}
        meta["target_simulator"] = target
        case_means = []
        for case in protocol["cases"]:
            rows = [records[case["name"]][i] for i in range(count)]
            episode_rows.extend([{**meta, **row} for row in rows])
            row = {**meta, "case": case["name"], "n_episodes": count}
            row.update({metric: sum(r[metric] for r in rows) / count for metric in METRICS})
            seed_rows.append(row)
            case_means.append(row)
        overall = {**meta, "case": "overall", "n_episodes": count * len(case_means)}
        overall.update({metric: sum(r[metric] for r in case_means) / len(case_means) for metric in METRICS})
        seed_rows.append(overall)
    atomic_json(output / "completeness.json", {"stage": stage, "complete": not incomplete,
                                               "incomplete_jobs": incomplete, "episodes": len(episode_rows)})
    if incomplete:
        raise RuntimeError(f"{len(incomplete)} incomplete jobs; see {output / 'completeness.json'}. No partial comparison is published.")
    for case in protocol["cases"]:
        hashes = {r["initial_conditions_sha256"] for r in episode_rows if r["case"] == case["name"]}
        if len(hashes) != 1:
            raise ValueError("Initial-condition manifests differ across evaluated policies: " + case["name"])
    expected = len(phase_entries(manifest, stage)) * len(protocol["cases"]) * count
    if len(episode_rows) != expected:
        raise ValueError("Unexpected episode count")
    summary, paired = summarize(seed_rows, stage, protocol)
    gaps, interactions = transfer_differences(seed_rows, protocol)
    write_csv(output / "episodes.csv", episode_rows)
    write_csv(output / "per_training_seed.csv", seed_rows)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "paired_method_differences.csv", paired)
    write_csv(output / "transfer_changes.csv", gaps)
    write_csv(output / "paired_transfer_interactions.csv", interactions)
    plots(output, summary, stage)
    import shutil
    analysis_sources = {}
    for name in ["analyze.py", "common.py", "runner.py"]:
        source = Path(__file__).with_name(name)
        destination = output / "source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        analysis_sources[name] = file_digest(source)
    atomic_json(output / "analysis.json", {
        "analysis_sources": analysis_sources,
        "coordinate_adapter": protocol["coordinate_adapter"],
        "study_identity": study["identity"], "stage": stage, "episode_count": len(episode_rows),
        "bootstrap_unit": "matched independent training seed", "bootstrap_resamples": 2000,
        "tracking_scores": "raw exp(-squared tracking error/0.25), normalized over the full 20s horizon; zero credit after falls",
        "rmse": "root mean squared planar vector/yaw-rate error over observed time before termination; interpret with survival",
        "overall": "equal weight per command case within each training seed",
        "transfer_interaction": "(SEM cross - SEM source) - (baseline cross - baseline source); sign depends on metric",
        "limitations": ["five training seeds", "same walking task", "nominal flat-ground evaluation",
                        "bootstrap intervals are exploratory, not a multiple-comparison significance test"],
    })
    print(f"Analyzed {len(episode_rows)} episodes: {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO / "logs/sim2sim")
    parser.add_argument("--stage", choices=["pilot", "full"], default="full")
    args = parser.parse_args()
    analyze(args.root, args.stage)


if __name__ == "__main__":
    main()
