"""Make publication figures from the portable, validated CSV files."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from summarize import check

OUT = Path("docs/train_vs_search/nick_overnight")
BLUE, TEAL, ORANGE, INK = "#245b80", "#177664", "#a54f24", "#253744"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.titlelocation": "left",
        "font.size": 11,
        "grid.alpha": 0.2,
        "text.color": INK,
    }
)


def save(name, fig):
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def gpu_figures():
    data = pd.read_csv(OUT / "gpu_by_command.csv")
    forward = data[data.command == "fwd_0.6"]
    forward.groupby(["terrain", "method"])[
        ["fall_rate", "survival_s_mean", "horizon_forward_mae_mps", "body_forward_travel_m_mean"]
    ].agg(["mean", "std", "min", "max"]).to_csv(OUT / "gpu_forward_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.1), layout="constrained")
    colors = [BLUE, TEAL]
    metrics = [
        ("body_forward_travel_m_mean", "Forward travel (m)", 1),
        ("horizon_forward_mae_mps", "Speed MAE (m/s)", 1),
        ("fall_rate", "Falls (%)", 100),
    ]
    for ax, (metric, label, scale) in zip(axes, metrics):
        for it, terrain in enumerate(["flat", "mixed"]):
            wide = forward[forward.terrain == terrain].pivot(index="seed", columns="method", values=metric)
            y = wide[["fastsac", "cma"]].values * scale
            x = np.array([0.0, 1.0]) + it * 2.7
            for pair in y:
                ax.plot(x, pair, alpha=0.48, color=colors[it], marker="o", mfc="white", ms=4)
            ax.plot(x, y.mean(axis=0), c=colors[it], marker="o", lw=3, ms=6)
        ax.set_xticks([0, 1, 2.7, 3.7], ["RL", "CMA", "RL", "CMA"])
        ax.set_title(label)
        ax.set_xlabel("Flat             Mixed + pushes")
        ax.grid(axis="y")
        if metric == "body_forward_travel_m_mean":
            ax.axhline(12, ls=":", lw=1.2, c=INK)
        if metric == "fall_rate":
            ax.set_ylim(-4, 104)
    save("matched_budget", fig)
    learning = pd.read_csv(OUT / "gpu_learning.csv")
    raw = learning[learning.tag == "RawEpisode/raw_rew_tracking_lin_vel"]
    fig, axes = plt.subplots(1, 2, figsize=(9.7, 3.6), layout="constrained")
    axes[0].plot([5, 10, 15], [4.4183, 22.8161, 24.3603], "o-", color=INK, lw=2.5)
    axes[0].set(title="Published G1 Rough · Fig. 3", ylabel="Linear velocity tracking reward")
    for (seed, d), color in zip(raw.groupby("seed"), [BLUE, TEAL, ORANGE]):
        axes[1].plot(d.seconds / 60, d.value, label=f"Seed {seed}", color=color)
    axes[1].set(title="Our training · MuJoCo Warp", ylabel="Raw episode tracking reward")
    for ax in axes:
        ax.set(xlim=(0, 15.3), xticks=[0, 5, 10, 15], xlabel="Training wall time (min)")
        ax.grid()
    axes[1].legend(loc="lower right", fontsize=9)
    save("paper_comparison", fig)


def cpu_figures():
    d = pd.read_csv(OUT / "steering_by_seed.csv")
    arms = ["raw", "calibrated", "raw_path", "path"]
    names = ["Original", "Speed gain", "Path only", "Gain + path"]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.1), layout="constrained")
    for ax, metric, title in zip(
        axes,
        ["loss", "abs_lateral", "abs_joint_work_j"],
        ["Forward-speed MAE (m/s)", "End offset from path (m)", "Absolute joint work (J)"],
    ):
        for fam, color in [("baseline", BLUE), ("sem", TEAL)]:
            y = d[d.family == fam].pivot(index="policy", columns="arm", values=metric)[arms]
            for row in y.to_numpy():
                ax.plot(range(4), row, lw=0.8, color=color, alpha=0.2)
            ax.plot(
                range(4), y.mean(), color=color, lw=2, marker="o", label="FastSAC" if fam == "baseline" else "+ SEM"
            )
        ax.set_xticks(range(4), names, rotation=21, ha="right", fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y")
    axes[0].legend(fontsize=8)
    save("factorial", fig)
    d = pd.read_csv(OUT / "online.csv")
    arms = ["raw", "calibrated", "online_5", "online_25"]
    names = ["Original", "Calibrated", "5 steps", "25 steps"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.1), layout="constrained")
    for ax, metric, title in zip(
        axes, ["loss", "median_plan_ms"], ["Forward-speed MAE (m/s)", "Typical planning time (ms)"]
    ):
        grouped = d.groupby(["policy", "arm"])[metric]
        y = (grouped.mean() if metric == "loss" else grouped.median()).unstack()[arms]
        for row in y.to_numpy():
            ax.plot(range(4), row, lw=1.2, color=BLUE, alpha=0.3)
        ax.plot(range(4), y.mean(), color=BLUE, lw=2.5, marker="o")
        ax.set_xticks(range(4), names, rotation=15, ha="right", fontsize=9)
        ax.set_title(title)
        ax.grid(axis="y")
    axes[1].axhline(20, ls=":", c=ORANGE, label="20 ms control tick")
    axes[1].legend(fontsize=9)
    save("online_planning", fig)


def fresh_transfer():
    files = sorted(Path("logs/nick_overnight/warp_transfer").glob("seed_*.csv"))
    portable = OUT / "warp_transfer.csv"
    d = pd.concat([pd.read_csv(f) for f in files]) if files else pd.read_csv(portable)
    d["controller"] = d.policy + "_" + d.arm
    arms = ["cma_raw", "fastsac_raw", "fastsac_gain", "fastsac_path", "fastsac_gain_path"]
    check(
        d,
        ["seed", "controller", "command", "push", "reset"],
        [[11, 22, 33], arms, [0.5, 0.6, 0.75], [0.0, 0.5], range(1010001, 1010011)],
    )
    assert np.isfinite(d.select_dtypes("number")).all().all()
    assert d.groupby(["seed", "policy"]).sha256.nunique().eq(1).all()
    d["abs_end_offset_m"] = d.lateral.abs()
    if files:
        d.to_csv(portable, index=False, float_format="%.9g")
    stats = d.groupby(["seed", "controller"])[
        ["loss", "distance", "fell", "abs_end_offset_m", "lateral_rms_m", "abs_joint_work_j"]
    ].mean()
    stats.to_csv(OUT / "warp_transfer_by_seed.csv", float_format="%.7g")
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.1), layout="constrained")
    for ax, metric, title in zip(
        axes, ["loss", "abs_end_offset_m"], ["Forward-speed MAE (m/s)", "End offset from path (m)"]
    ):
        y = stats[metric].unstack()[arms[1:]]
        for row in y.to_numpy():
            ax.plot(range(4), row, alpha=0.45, c=BLUE, lw=1.5)
        ax.plot(range(4), y.mean(), marker="o", lw=2.5, c=BLUE)
        ax.set_xticks(
            range(4), ["Original", "Gain 1.6×", "Path only", "Gain + path"], rotation=15, ha="right", fontsize=9
        )
        ax.grid(axis="y")
        ax.set_title(title)
    save("fresh_transfer", fig)


def fresh_calibration():
    files = sorted(Path("logs/nick_overnight/warp_calibration").glob("warp_*.csv"))
    portable = OUT / "warp_calibration.csv"
    data = pd.concat([pd.read_csv(p) for p in files]) if files else pd.read_csv(portable)
    policies = [f"warp_{seed}" for seed in (11, 22, 33)]
    tuning = data[data.split == "calibration"]
    tests = data[data.split == "test"]
    check(
        tuning,
        ["policy", "command", "command_gain", "reset"],
        [policies, [0.3, 0.6], [0.8, 1.0, 1.2, 1.4, 1.6], range(910001, 910005)],
    )
    check(
        tests,
        ["policy", "command", "condition", "arm", "reset"],
        [
            policies,
            [0.5, 0.75],
            ["flat", "push", "stiffer"],
            ["identity", "fixed", "fixed_high", "selected"],
            range(930001, 930011),
        ],
    )
    assert np.isfinite(data.select_dtypes("number")).all().all()
    for policy in policies:
        scores = tuning[tuning.policy == policy].groupby("command_gain").loss.mean()
        selected = tests[(tests.policy == policy) & (tests.arm == "selected")].command_gain
        assert selected.eq(scores.idxmin()).all()
    if files:
        data.to_csv(portable, index=False, float_format="%.9g")
    tests.groupby(["policy", "arm"])[["command_gain", "loss", "fell"]].mean().to_csv(
        OUT / "warp_calibration_by_seed.csv", float_format="%.7g"
    )


if __name__ == "__main__":
    cpu_figures()
    gpu_figures()
    fresh_transfer()
    fresh_calibration()
