"""Validate experiment pairing; write portable per-episode tables and slide figures."""

import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("logs/nick_overnight")
OUT = Path("docs/train_vs_search/nick_overnight")
BLUE = "#235d86"
ORANGE = "#af521e"
TEAL = "#237769"
OUT.mkdir(parents=True, exist_ok=True)


def dataset(src, keys, domains, filename):
    df = pd.concat([pd.read_csv(p, engine="python") for p in sorted((ROOT / src).glob("*.csv"))], ignore_index=True)
    check(df, keys, domains)
    assert np.isfinite(df.select_dtypes("number")).all().all()
    assert df.fell.isin([0, 1]).all()
    df.to_csv(OUT / filename, index=False, float_format="%.10g")
    return df


def check(df, keys, domains):
    expected = set(itertools.product(*domains))
    observed = set(df[keys].itertuples(index=False, name=None))
    assert len(df) == len(expected) and observed == expected, (keys, len(df), len(expected))


def figure(name, fig):
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def grouped(df, keys, name):
    result = (
        df.groupby(keys)
        .agg(n=("fell", "size"), falls=("fell", "sum"), distance=("distance", "mean"), speed_mae=("speed_mae", "mean"))
        .reset_index()
    )
    result.to_csv(OUT / name, index=False, float_format="%.6g")
    return result


def main():
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 11,
            "axes.titlelocation": "left",
            "axes.axisbelow": True,
            "grid.alpha": 0.20,
        }
    )
    rl = [f"{m}_{s}" for m in ["baseline", "sem"] for s in range(1, 6)]
    gait = [f"{m}_{s}" for m in ["nominal", "varying_gain"] for s in [11, 22, 33]]
    cond = [(0.3, 1.0, 0.0), (0.5, 1.0, 0.0), (0.8, 1.0, 0.0), (0.5, 0.75, 0.0), (0.5, 1.25, 0.0), (0.5, 1.0, 0.5)]
    dep = pd.concat([pd.read_csv(p, engine="python") for p in sorted((ROOT / "deployment/full").glob("*.csv"))])
    dep["condition"] = list(zip(dep.command, dep.stiffness, dep.push))
    check(dep, ["policy", "condition", "reset"], [rl + gait + ["stand", "released"], cond, range(820001, 820011)])
    assert np.isfinite(dep.select_dtypes("number")).all().all()
    assert dep.groupby("policy").sha256.nunique().eq(1).all()
    dep.drop(columns="condition").to_csv(OUT / "deployment.csv", index=False, float_format="%.10g")
    grouped(dep, ["policy", "command", "stiffness", "push"], "deployment_summary.csv")
    gain = pd.concat([pd.read_csv(p, engine="python") for p in (ROOT / "gains").glob("*.csv")])
    gain["setting"] = list(zip(gain.model, gain.pose, gain.gains))
    setups = [
        ("source", "source", "source"),
        *itertools.product(["target"], ["target", "source"], ["source", "target"]),
    ]
    check(gain, ["policy", "setting", "reset"], [gait, setups, range(820001, 820011)])
    a = gain[gain.setting == ("target", "target", "target")].sort_values(["policy", "reset"])
    b = dep[dep.policy.isin(gait) & (dep.condition == (0.5, 1.0, 0.0))].sort_values(["policy", "reset"])
    assert np.allclose(a.distance, b.distance)
    gain.drop(columns="setting").to_csv(OUT / "gain_transfer.csv", index=False, float_format="%.10g")
    adapt = dataset(
        "adapt",
        ["policy", "generation", "reset"],
        [[f"{m}_{s}" for m in ["source", "cold"] for s in [11, 22, 33]], [0, 5, 15, 30], range(820001, 820011)],
        "adapt.csv",
    )
    grouped(adapt, ["policy", "generation"], "adapt_summary.csv")
    cal = pd.concat([pd.read_csv(p, engine="python") for p in (ROOT / "calibration").glob("*.csv")], ignore_index=True)
    tuning = cal[cal.split == "calibration"]
    tests = cal[cal.split == "test"].copy()
    check(
        tuning,
        ["policy", "command", "command_gain", "reset"],
        [rl, [0.3, 0.6], [0.8, 1.0, 1.2, 1.4, 1.6], range(910001, 910005)],
    )
    check(
        tests,
        ["policy", "command", "condition", "arm", "reset"],
        [rl, [0.5, 0.75], ["flat", "push", "stiffer"], ["identity", "fixed", "selected"], range(930001, 930011)],
    )
    for name in rl:
        best = tuning[tuning.policy == name].groupby("command_gain").loss.mean().idxmin()
        assert np.allclose(tests[(tests.policy == name) & (tests.arm == "selected")].command_gain, best)
    assert np.allclose(cal.loss, (cal.speed_mae * cal.seconds + (10 - cal.seconds) * cal.command) / 10)
    cal.to_csv(OUT / "calibration.csv", index=False, float_format="%.10g")
    tests["family"] = tests.policy.str.rsplit("_", n=1).str[0]
    tests["abs_lateral"] = tests.lateral.abs()
    per = tests.groupby(["family", "policy", "arm"])[["loss", "abs_lateral", "fell"]].mean()
    per.to_csv(OUT / "calibration_by_seed.csv", float_format="%.6g")
    comp = dataset(
        "calibration_control",
        ["policy", "command", "arm", "reset"],
        [rl, [0.15, 0.5, 0.75, 1.0], ["identity", "fixed_high", "other_seeds", "selected"], range(980001, 980011)],
        "calibration_control.csv",
    )
    endpoint = comp[comp.command == 1.0].pivot(index=["policy", "reset"], columns="arm", values="distance")
    assert np.allclose(endpoint, endpoint.iloc[:, [0]])
    online = dataset(
        "online",
        ["policy", "command", "push", "arm", "reset"],
        [rl[:5], [0.5, 0.75], [0.0, 0.5], ["raw", "calibrated", "online_5", "online_25"], range(960001, 960006)],
        "online.csv",
    )
    online.groupby(["policy", "arm"]).agg(
        loss=("loss", "mean"),
        falls=("fell", "sum"),
        avg_extra_steps=("extra_steps", "mean"),
        median_tick_ms=("median_plan_ms", "median"),
        misses=("deadline_misses", "sum"),
        plans=("planning_ticks", "sum"),
    ).to_csv(OUT / "online_by_seed.csv", float_format="%.5g")
    steering = dataset(
        "steering_factorial",
        ["policy", "command", "push", "arm", "reset"],
        [
            rl,
            [0.5, 0.75],
            [0.0, 0.5],
            ["raw", "raw_heading", "raw_path", "calibrated", "heading", "path"],
            range(990001, 990011),
        ],
        "steering.csv",
    )
    pilot_files = sorted((ROOT / "steering").glob("*.csv"))
    if pilot_files:
        original = pd.concat([pd.read_csv(f) for f in pilot_files])
        paired = original.merge(steering, on=["policy", "arm", "reset", "command", "push"], validate="one_to_one")
        assert len(paired) == len(original) == 1600
        assert np.allclose(paired.distance_x, paired.distance_y, rtol=0, atol=1e-10)
    steering["abs_lateral"] = steering.lateral.abs()
    steering["family"] = steering.policy.str.split("_").str[0]
    seed_metrics = steering.groupby(["family", "policy", "arm"])[
        ["loss", "abs_lateral", "lateral_rms_m", "abs_joint_work_j", "distance", "fell"]
    ].mean()
    seed_metrics.to_csv(OUT / "steering_by_seed.csv", float_format="%.7g")
    trajectory = pd.concat(
        [
            pd.DataFrame(np.load(ROOT / "steering_factorial" / f"{arm}.npy")[:, :2], columns=["x", "y"]).assign(arm=arm)
            for arm in ["raw", "calibrated", "heading", "path"]
        ],
        ignore_index=True,
    )
    trajectory.to_csv(OUT / "example_path.csv", index=False, float_format="%.8g")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), layout="constrained", gridspec_kw={"width_ratios": [1.25, 1]})
    colors = [("#667783", "Original"), (ORANGE, "Speed gain"), ("#7f6696", "Gain + heading"), (TEAL, "Gain + path")]
    for arm, (color, label) in zip(["raw", "calibrated", "heading", "path"], colors):
        path = trajectory[trajectory.arm == arm]
        axes[0].plot(path.x, path.y, lw=2.3, color=color, label=label)
    axes[0].axhline(0, c="black", lw=0.7, ls="--")
    axes[0].set(xlabel="Forward position (m)", ylabel="Lateral position (m)", title="One held-out G1 walk")
    axes[0].set_aspect("equal", adjustable="datalim")
    axes[0].grid()
    axes[0].legend(fontsize=8, loc="best", ncol=2)
    for name, color in [("baseline", BLUE), ("sem", TEAL)]:
        series = seed_metrics.loc[name].abs_lateral.unstack()[["raw", "calibrated", "heading", "path"]]
        for vals in series.to_numpy():
            axes[1].plot(range(4), vals, color=color, alpha=0.22, lw=1)
        axes[1].plot(
            range(4),
            series.mean().values,
            "o-",
            color=color,
            lw=2.5,
            label="FastSAC" if name == "baseline" else "+ SEM",
        )
    axes[1].set(
        xticks=range(4),
        xticklabels=["Original", "Gain", "+ heading", "+ path"],
        ylabel="Mean absolute end offset (m)",
        title="Five training seeds per family",
    )
    axes[1].legend(fontsize=9)
    axes[1].grid(axis="y")
    figure("steering", fig)
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.6), layout="constrained")
    for i, (family, title, color) in enumerate([("baseline", "FastSAC", BLUE), ("sem", "FastSAC + SEM", TEAL)]):
        series = per.loc[family].loss.unstack()[["identity", "fixed", "selected"]]
        for vals in series.to_numpy():
            ax[i].plot(range(3), vals, color=color, alpha=0.3, lw=1.3)
        ax[i].plot(range(3), series.mean().values, "o-", color=color, lw=3)
        ax[i].set(xticks=range(3), xticklabels=["Original", "Fixed 1.2×", "Calibrated"], ylim=(0.10, 0.29), title=title)
        ax[i].grid(axis="y")
    ax[0].set_ylabel("10-second forward-speed MAE (m/s)")
    figure("calibration", fig)
    fig, ax = plt.subplots(1, 2, figsize=(9.7, 3.9), layout="constrained")
    base = dep[dep.condition == (0.5, 1.0, 0.0)].groupby("policy").distance.mean()
    for s in range(1, 6):
        ax[0].plot([0, 1], [base[f"baseline_{s}"], base[f"sem_{s}"]], "o-", color=BLUE, alpha=0.65)
    ax[0].axhline(base.released, ls=":", color=ORANGE, label="Released FastSAC")
    ax[0].set(
        xticks=[0, 1],
        xticklabels=["FastSAC", "FastSAC + SEM"],
        xlim=(-0.25, 1.25),
        ylabel="Distance in 10 s (m)",
        title="Five paired training seeds",
    )
    ax[0].legend(fontsize=9)
    ax[0].grid(axis="y")
    groups = [("source", "source", "source"), ("target", "target", "target"), ("target", "source", "source")]
    vals = []
    for g in groups:
        vals.append(gain[gain.setting == g].groupby("policy").distance.mean().sort_index().values)
    for v in np.array(vals).T:
        ax[1].plot(range(3), v, color=TEAL, alpha=0.35)
    ax[1].plot(range(3), np.mean(vals, axis=1), "o-", color=TEAL, lw=3)
    ax[1].set(
        xticks=range(3),
        xticklabels=["Source", "Target", "Target + source\npose and gains"],
        ylabel="Distance before fall or 10 s (m)",
        title="Six frozen CMA gaits",
    )
    ax[1].grid(axis="y")
    figure("transfer", fig)
    print("validated", len(dep), len(gain), len(adapt), len(cal), len(comp), len(online), len(steering))


if __name__ == "__main__":
    main()
