"""Validate the matched-budget runs and export their raw endpoint measurements."""

import csv
import hashlib
import json
import math
import shutil
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path("logs/nick_overnight/gpu")
OUT = Path("docs/train_vs_search/nick_overnight")
TAGS = ["Episode/rew_tracking_lin_vel", "RawEpisode/raw_rew_tracking_lin_vel"]
COMMANDS = {"stand", "fwd_0.3", "fwd_0.6", "fwd_1.0", "back_0.3", "side_0.3", "turn_0.5", "fwd_0.5_turn_0.5"}


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    evaluation, budget, learning = [], [], []
    for seed in (11, 22, 33):
        dirs = [d for d in ROOT.glob(f"*_{seed}") if (d / "cma_mixed.json").is_file()]
        assert len(dirs) == 1, (seed, dirs)
        run = dirs[0]
        endpoint = json.loads((run / "endpoint.json").read_text())
        cma = json.loads((run / "cma/cma_state.json").read_text())
        generations = json.loads((run / "cma/cma_log.json").read_text())
        assert endpoint["seed"] == seed and 0 < endpoint["seconds"] <= 900
        assert 0 < cma["wall_s"] <= 900 and cma["policy"] == "gait"
        assert cma["lam"] == cma["envs_per_cand"] == 64
        assert cma["gen"] == len(generations) and generations[-1]["gen"] + 1 == cma["gen"]
        assert all(math.isfinite(p) for p in cma["mean_params"])
        assert all(math.isfinite(record[k]) for record in generations for k in ("fit_mean", "fit_best", "sigma"))
        dest = OUT / "gpu" / f"seed_{seed}"
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("cma/cma_state.json", "cma/cma_log.json", "endpoint.json", "frozen/holosoma_config.yaml"):
            shutil.copy2(run / name, dest / Path(name).name)
        step = int(Path(endpoint["checkpoint"]).stem.split("_")[-1])
        ck_file = run / "frozen" / endpoint["checkpoint"]
        (event_file,) = (run / "train").rglob("events.out.tfevents.*")
        actor_file = (event_file.parent / endpoint["checkpoint"]).with_suffix(".onnx")
        model_dir = ROOT.parent / "models" / f"seed_{seed}"
        model_dir.mkdir(parents=True, exist_ok=True)
        for source in (ck_file, actor_file, run / "frozen/holosoma_config.yaml", run / "cma/cma_state.json"):
            shutil.copy2(source, model_dir / source.name)
        events = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
        events.Reload()
        start = float((run / "start").read_text())
        for tag in TAGS:
            values = events.Scalars(tag)
            assert values and all(math.isfinite(x.value) for x in values)
            for x in values:
                if 0 <= x.wall_time - start <= 900:
                    learning.append(dict(seed=seed, step=x.step, seconds=x.wall_time - start, tag=tag, value=x.value))
        budget.append(
            dict(
                seed=seed,
                job=run.name.split("_")[0],
                checkpoint_step=step,
                checkpoint_seconds=endpoint["seconds"],
                fastsac_env_steps=(step + 1) * 4096,
                cma_seconds=cma["wall_s"],
                generations=cma["gen"],
                cma_env_steps=generations[-1]["env_steps"],
                checkpoint_sha256=hashlib.sha256(ck_file.read_bytes()).hexdigest(),
                onnx_sha256=hashlib.sha256(actor_file.read_bytes()).hexdigest(),
            )
        )
        for method in ("fastsac", "cma"):
            for condition in ("flat", "mixed"):
                path = run / f"{method}_{condition}.json"
                result = json.loads(path.read_text())
                assert result["max_command_deviation"] == 0, path
                assert result["n_envs"] == 1024 and math.isclose(result["steps"] * result["policy_dt"], 20)
                assert set(result["groups"]) == COMMANDS
                assert result["controller"] == ("fastsac" if method == "fastsac" else "cma_gait_mean")
                for cmd, metrics in result["groups"].items():
                    n, rate = metrics["n"], metrics["fall_rate"]
                    assert n == 128 and 0 <= rate <= 1 and (n * rate).is_integer()
                    assert 0 < metrics["survival_s_mean"] <= 20.001
                    assert all(
                        math.isfinite(metrics[k]) for k in ("body_forward_travel_m_mean", "horizon_forward_mae_mps")
                    )
                    row = dict(seed=seed, method=method, terrain=condition, command=cmd)
                    for k, value in metrics.items():
                        if k != "command":
                            row[k] = value if math.isfinite(value) else ""
                            if not math.isfinite(value):
                                # No surviving episode contributed to that conditional velocity metric.
                                metrics[k] = None
                    evaluation.append(row)
                (dest / path.name).write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    assert len(evaluation) == 3 * 2 * 2 * 8
    write_csv("gpu_by_command.csv", evaluation)
    write_csv("gpu_budget.csv", budget)
    write_csv("gpu_learning.csv", learning)
    print("Validated 3 paired seeds, 12 frozen evaluations, 12,288 episodes and", len(learning), "scalar points")


if __name__ == "__main__":
    main()
