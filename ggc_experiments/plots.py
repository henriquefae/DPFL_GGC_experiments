"""Matplotlib figures for the experiment notebook.

Every public function returns a Figure and leaves showing or saving it to the
caller. Shaded bands describe one sample standard deviation across independent
seed-level runs; they are not confidence intervals and do not treat GGC restarts
on one data set as independent data replications.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np

if TYPE_CHECKING:
    from .experiments import FrozenExperiment, SimulationResult


def _column(rows: Sequence[dict], key: str) -> np.ndarray:
    if not rows:
        raise ValueError("At least one experiment record is required.")
    values = np.asarray([row[key] for row in rows], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Plot column {key!r} contains nonfinite values.")
    return values


def _decorate(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(True, alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)


def _count_axis(ax) -> None:
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=2))
    ax.set_ylim(bottom=-0.1)


def _band(ax, x, mean, std, label: str, color: str) -> None:
    ax.plot(x, mean, color=color, linewidth=1.8, label=label)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.16)


def _summary(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (
        values.mean(axis=0),
        values.std(axis=0, ddof=1) if values.shape[0] > 1 else np.zeros(values.shape[1:]),
    )


def plot_frozen(experiment: FrozenExperiment, show_best: bool = False) -> Figure:
    """Rewards, gaps, witnesses, and reward distribution on one frozen table.

    ``show_best=True`` adds the best-so-far selection across restarts as a
    distinct diagnostic; this is not the ordinary single-call GGC procedure.
    """
    rows = sorted(experiment.records, key=lambda row: row["restart"])
    x = _column(rows, "restart")
    reward = _column(rows, "reward")
    mean_reward = _column(rows, "mean_reward")
    gap = _column(rows, "gap")
    mean_gap = _column(rows, "mean_gap")
    violations = _column(rows, "violations")
    optimum = float(rows[0]["optimal_reward"])
    plotted_rewards = np.concatenate((reward, mean_reward, [optimum]))
    near_constant = np.ptp(plotted_rewards) <= 1e-10 * max(1.0, abs(optimum))
    reward_center = float((plotted_rewards.min() + plotted_rewards.max()) / 2)
    reward_padding = max(1e-3, 0.03 * max(abs(optimum), abs(reward_center)))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    fig.suptitle("Frozen models: independent GGC restarts", fontsize=14)

    ax = axes[0, 0]
    ax.plot(x, reward, ".", color="C0", alpha=0.3, markersize=3, label="One GGC call")
    ax.plot(x, mean_reward, color="C0", linewidth=2, label="Running mean")
    ax.axhline(optimum, color="C1", linestyle="--", label="Exact OPT")
    if show_best:
        ax.plot(x, _column(rows, "best_so_far_reward"), color="0.35", linestyle=":",
                label="Best so far (restart selection)")
    _decorate(ax, "Achieved reward and fixed optimum", "GGC restart", "Negative half-MSE (higher is better)")
    if near_constant:
        # A constant result is meaningful. Do not magnify rounding drift in
        # its running mean into an apparent reward trajectory.
        ax.set_ylim(reward_center - reward_padding, reward_center + reward_padding)
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(x, gap, ".", color="C3", alpha=0.3, markersize=3, label="One GGC call")
    ax.plot(x, mean_gap, color="C3", linewidth=2, label="Running mean gap")
    ax.axhline(0, color="0.4", linewidth=0.8)
    _decorate(ax, "Selection gap to exact OPT", "GGC restart", "OPT reward - chosen reward")
    max_gap = float(max(gap.max(), mean_gap.max()))
    ax.set_ylim(bottom=0, top=1e-3 if max_gap == 0 else max_gap * 1.08)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot(x, violations, ".", color="C4", alpha=0.35, markersize=3, label="Witnesses per call")
    ax.plot(x, np.cumsum(violations) / x, color="C4", linewidth=2, label="Running mean count")
    _decorate(ax, "Visited raw-gain violations", "GGC restart", "Count of a + b < -tolerance")
    _count_axis(ax)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    bins = max(1, min(30, int(np.sqrt(len(rows)))))
    histogram_range = None
    if near_constant:
        bins = 9
        histogram_range = (reward_center - reward_padding, reward_center + reward_padding)
    ax.hist(reward, bins=bins, range=histogram_range, color="C0", alpha=0.75,
            edgecolor="white", label="GGC calls")
    ax.axvline(optimum, color="C1", linestyle="--", linewidth=1.8, label="Exact OPT")
    _decorate(ax, "Distribution across restarts", "Negative half-MSE", "Number of calls")
    if near_constant:
        ax.set_xlim(*histogram_range)
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    _count_axis(ax)
    ax.legend(fontsize=8)
    return fig


def plot_sweep(
    records: Sequence[dict], title: str = "Sensitivity across conditions",
    xlabel: str = "Condition level",
) -> Figure:
    """Plot condition means and one sample SD across seed-level summary rows.

    Each row must summarize one data seed at one ``level``. In particular,
    individual GGC restarts are not the replication unit. A single row per
    level gives a zero-width band rather than an estimated uncertainty bound.
    """
    if not records:
        raise ValueError("At least one sweep record is required.")
    levels = np.asarray(sorted({float(row["level"]) for row in records}))
    if not np.isfinite(levels).all():
        raise ValueError("Sweep levels must be finite.")
    grouped = [[row for row in records if float(row["level"]) == level] for level in levels]
    keys = ["mean_violations", "violation_rate", "global_violation_fraction", "mean_gap", "mean_reward", "optimal_reward"]
    summaries = {}
    for key in keys:
        arrays = [_column(group, key) for group in grouped]
        summaries[key] = (
            np.asarray([array.mean() for array in arrays]),
            np.asarray([array.std(ddof=1) if len(array) > 1 else 0.0 for array in arrays]),
        )

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    fig.suptitle(title + "\nBands: +/-1 sample SD across seed-level rows; one row gives zero width", fontsize=12)

    ax = axes[0, 0]
    _band(ax, levels, *summaries["mean_violations"], "Witnesses per GGC call", "C4")
    _decorate(ax, "Mean number of visited witnesses", xlabel, "Mean count per call")
    ax.set_ylim(bottom=-0.1)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    _band(ax, levels, *summaries["violation_rate"], "Visited decision fraction", "C4")
    _band(ax, levels, *summaries["global_violation_fraction"], "Global adjacent-check fraction", "C2")
    _decorate(ax, "Path diagnostics and global audit", xlabel, "Fraction (different denominators)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    _band(ax, levels, *summaries["mean_gap"], "Mean gap to exact OPT", "C3")
    ax.axhline(0, color="0.4", linewidth=0.8)
    _decorate(ax, "Selection gap", xlabel, "OPT reward - chosen reward")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    _band(ax, levels, *summaries["mean_reward"], "Mean GGC reward", "C0")
    _band(ax, levels, *summaries["optimal_reward"], "Exact OPT reward", "C1")
    _decorate(ax, "Reward depends on the condition", xlabel, "Negative half-MSE (higher is better)")
    ax.legend(fontsize=8)
    return fig


def plot_dpfl(simulation: SimulationResult, client: int = 0) -> Figure:
    """Six requested and diagnostic trajectories for one client in one run."""
    rows = sorted(simulation.for_client(client), key=lambda row: row["round"])
    t = _column(rows, "round")
    chosen = _column(rows, "ggc_reward")
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), layout="constrained")
    fig.suptitle(f"DPFL simulation: client {client}, same-round frozen comparisons", fontsize=14)

    ax = axes[0, 0]
    ax.plot(t, _column(rows, "optimal_reward"), color="C1", label="Exact OPT")
    ax.plot(t, chosen, color="C0", label="Chosen by GGC")
    ax.plot(t, _column(rows, "local_reward"), color="C2", linestyle="--", label="Local-only snapshot")
    _decorate(ax, "Current reward and available optimum", "DPFL round", "Negative half-MSE")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(t, chosen, color="C0", alpha=0.55, label="Current chosen reward")
    ax.plot(t, _column(rows, "mean_reward"), color="C0", linewidth=2, label="Historical running mean")
    _decorate(ax, "Reward history (changing objectives)", "DPFL round", "Negative half-MSE")
    ax.legend(fontsize=8)

    ax = axes[0, 2]
    ax.plot(t, _column(rows, "violations"), color="C4", marker="o", markersize=3)
    _decorate(ax, "Witnessed raw-gain violations", "DPFL round", "Count of a + b < -tolerance")
    _count_axis(ax)

    ax = axes[1, 0]
    ax.plot(t, _column(rows, "gap"), color="C3", alpha=0.55, label="Current gap")
    ax.plot(t, _column(rows, "mean_gap"), color="C3", linewidth=2, label="Running mean gap")
    ax.axhline(0, color="0.4", linewidth=0.8)
    _decorate(ax, "Selection quality relative to current OPT", "DPFL round", "OPT reward - chosen reward")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.plot(t, _column(rows, "collaboration_gain"), color="C2", alpha=0.55, label="Current gain")
    ax.plot(t, _column(rows, "mean_collaboration_gain"), color="C2", linewidth=2, label="Running mean gain")
    ax.axhline(0, color="0.4", linewidth=0.8)
    _decorate(ax, "Benefit over the same-round local model", "DPFL round", "Chosen reward - local reward")
    ax.legend(fontsize=8)

    ax = axes[1, 2]
    ax.plot(t, _column(rows, "violation_severity"), color="C5", marker="o", markersize=3)
    _decorate(ax, "Magnitude of witnessed violations", "DPFL round", "Sum of witnessed -(a + b)")
    ax.set_ylim(bottom=-0.01 * max(1e-8, max(_column(rows, "violation_severity"))))
    return fig


def plot_replications(simulations: Sequence[SimulationResult], client: int = 0) -> Figure:
    """Across-run mean and sample SD on aligned rounds for the focus client."""
    if not simulations:
        raise ValueError("At least one simulation is required.")
    groups = [sorted(sim.for_client(client), key=lambda row: row["round"]) for sim in simulations]
    rounds = _column(groups[0], "round")
    for group in groups[1:]:
        other_rounds = _column(group, "round")
        if not np.array_equal(other_rounds, rounds):
            raise ValueError("Replications must have the same client and round indices.")
    metrics = [
        ("ggc_reward", "Selected reward", "Negative half-MSE", "C0"),
        ("gap", "Gap to the same-round exact OPT", "OPT reward - chosen reward", "C3"),
        ("violations", "Witnessed violations per selection", "Count", "C4"),
        ("violation_severity", "Violation severity", "Sum of witnessed -(a + b)", "C5"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    fig.suptitle(
        f"DPFL replications: client {client}, {len(simulations)} independent runs\n"
        "Bands: +/-1 sample SD; a single run gives zero width (not a confidence interval)",
        fontsize=12,
    )
    for ax, (key, title, ylabel, color) in zip(axes.flat, metrics):
        values = np.asarray([_column(group, key) for group in groups])
        mean, std = _summary(values)
        _band(ax, rounds, mean, std, "Across-run mean", color)
        _decorate(ax, title, "DPFL round", ylabel)
        if key == "violations":
            _count_axis(ax)
        ax.legend(fontsize=8)
    return fig
