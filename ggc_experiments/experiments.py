"""Frozen restarts, paired sweeps, and synchronous DPFL on linear regression.

Exact OPT is a diagnostic on the same reward table as GGC. It never changes
the simulated training trajectory. All budgets count external peers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .data import (
    ClientData, local_opt, make_regression_clients, validation_shift, warmup_models,
)
from .objective import RewardTable
from .selection import GGCResult, ggc


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


@dataclass
class FrozenExperiment:
    table: RewardTable
    records: list[dict]
    example_result: GGCResult
    audit: dict


@dataclass
class SweepResult:
    kind: str
    values: tuple[float, ...]
    records: list[dict]
    experiments: list[FrozenExperiment]


@dataclass
class SimulationResult:
    records: list[dict]
    model_history: np.ndarray
    local_history: np.ndarray
    neighborhoods: tuple[tuple[int, ...], ...]

    def for_client(self, client: int = 0) -> list[dict]:
        return [row for row in self.records if row["client"] == client]


def run_frozen(
    table: RewardTable, restarts: int = 500, seed: int = 0, tolerance: float = 1e-10,
) -> FrozenExperiment:
    """Independent fresh GGC states on one immutable objective; no model updates."""
    restarts = _positive_integer(restarts, "restarts")
    rng = np.random.default_rng(seed)
    _, optimal_reward = table.optimum()
    records = []
    total_reward = total_gap = 0.0
    best = -np.inf
    example = None
    for r in range(1, restarts + 1):
        result = ggc(table, rng=rng, tolerance=tolerance)
        if example is None:
            example = result
        gap = max(0.0, optimal_reward - result.reward)
        total_reward += result.reward
        total_gap += gap
        best = max(best, result.reward)
        records.append({
            "restart": r, "selected_mask": result.selected_mask,
            "selected_count": len(result.selected_peers), "reward": result.reward,
            "optimal_reward": optimal_reward, "local_reward": table.reward(0),
            "gap": gap, "mean_reward": total_reward / r, "mean_gap": total_gap / r,
            "best_so_far_reward": float(best), "violations": result.violations,
            "visited": result.visited, "violation_rate": result.violation_rate,
            "violation_severity": result.violation_severity,
        })
    return FrozenExperiment(table, records, example, table.submodularity_audit(tolerance))


def summarize_frozen(experiment: FrozenExperiment, tolerance: float = 1e-10) -> dict:
    """One observation per frozen objective, useful for paired seed-level sweeps."""
    rows = experiment.records
    visited = sum(row["visited"] for row in rows)
    reward = np.asarray([row["reward"] for row in rows])
    optimum = rows[0]["optimal_reward"]
    audit = experiment.audit
    return {
        "restarts": len(rows), "mean_reward": float(reward.mean()),
        "std_reward": float(reward.std(ddof=1)) if len(rows) > 1 else 0.0,
        "optimal_reward": optimum, "local_reward": rows[0]["local_reward"],
        "mean_gap": float(np.mean([row["gap"] for row in rows])),
        "mean_violations": float(np.mean([row["violations"] for row in rows])),
        "violation_rate": sum(row["violations"] for row in rows) / visited if visited else 0.0,
        "mean_severity": float(np.mean([row["violation_severity"] for row in rows])),
        "mean_selected": float(np.mean([row["selected_count"] for row in rows])),
        "optimum_hit_rate": float(np.mean(np.abs(reward - optimum) <= tolerance)),
        "global_violation_count": audit["violations"],
        "global_violation_fraction": audit["fraction"], "global_checks": audit["checks"],
    }


def validation_shift_sweep(
    models: np.ndarray, clients: Sequence[ClientData], target: int = 0,
    shifts: Sequence[float] = (0, 0.25, 0.5, 1, 2), restarts: int = 500,
    seed: int = 0, budget: int | None = None, direction: np.ndarray | None = None,
    tolerance: float = 1e-10,
) -> SweepResult:
    """Hold every model fixed and change only the target validation objective.

    Labels preserve their base residual noise. The same GGC random seed is used
    across levels, pairing shuffles/draws when the visited decision counts agree.
    This is validation-distribution sensitivity, not new local training.
    """
    values = tuple(float(value) for value in shifts)
    if not values or not np.isfinite(values).all():
        raise ValueError("shifts must be a nonempty finite sequence")
    experiments, records = [], []
    for level in values:
        validation = validation_shift(
            clients[target].validation, clients[target].theta, level, direction,
        )
        table = RewardTable(models, target, validation, budget=budget)
        result = run_frozen(table, restarts, seed, tolerance)
        experiments.append(result)
        records.append({"level": level, **summarize_frozen(result, tolerance)})
    return SweepResult("validation_shift", values, records, experiments)


def heterogeneity_sweep(
    heterogeneities: Sequence[float] = (0, 0.25, 0.5, 1, 2), n_clients: int = 7,
    n_train: int = 200, n_validation: int = 500, n_test: int = 500,
    noise_std: float = 0.1, focus_client: int = 0, warmup_steps: int = 5,
    learning_rate: float = 0.05, restarts: int = 500, data_seed: int = 42,
    ggc_seed: int = 100, budget: int | None = None, tolerance: float = 1e-10,
) -> SweepResult:
    """Paired data draws across task spreads, with a new frozen warm-up per level."""
    values = tuple(float(value) for value in heterogeneities)
    if not values or not np.isfinite(values).all():
        raise ValueError("heterogeneities must be a nonempty finite sequence")
    experiments, records = [], []
    for level in values:
        clients = make_regression_clients(
            n_clients=n_clients, n_train=n_train, n_validation=n_validation, n_test=n_test,
            heterogeneity=level, noise_std=noise_std, seed=data_seed, focus_client=focus_client,
        )
        models = warmup_models(clients, steps=warmup_steps, learning_rate=learning_rate)
        table = RewardTable(models, focus_client, clients[focus_client].validation, budget=budget)
        result = run_frozen(table, restarts, ggc_seed, tolerance)
        experiments.append(result)
        records.append({"level": level, **summarize_frozen(result, tolerance)})
    return SweepResult("inter_client_heterogeneity", values, records, experiments)


def simulate_dpfl(
    clients: Sequence[ClientData], rounds: int = 40, local_steps: int = 5,
    learning_rate: float = 0.05, warmup_steps: int = 5,
    initial_models: np.ndarray | None = None, budget: int | None = None,
    candidate_neighborhoods: Sequence[Sequence[int]] | None = None,
    aggregation_weights: np.ndarray | None = None, seed: int = 100,
    tolerance: float = 1e-10, audit_submodularity: bool = True,
) -> SimulationResult:
    """LocalOpt -> frozen snapshot -> exact diagnostics and GGC -> simultaneous update.

    Default neighborhoods are fixed and contain all other clients. This removes
    initial BGGC graph-construction effects from the mechanism study. Supplied
    neighborhoods also remain fixed throughout. Only GGC chooses the trajectory.
    """
    rounds = _positive_integer(rounds, "rounds")
    if not clients:
        raise ValueError("at least one client is required")
    n_clients, dimension = len(clients), clients[0].train.x.shape[1]
    if initial_models is None:
        models = warmup_models(clients, steps=warmup_steps, learning_rate=learning_rate)
    else:
        models = np.array(initial_models, dtype=float, copy=True)
        if models.shape != (n_clients, dimension) or not np.isfinite(models).all():
            raise ValueError("initial_models must be a finite (n_clients, dimension) array")
    if candidate_neighborhoods is None:
        neighborhoods = tuple(tuple(j for j in range(n_clients) if j != k) for k in range(n_clients))
    else:
        if len(candidate_neighborhoods) != n_clients:
            raise ValueError("one candidate neighborhood is required per client")
        neighborhoods = tuple(tuple(peers) for peers in candidate_neighborhoods)

    # Separate streams make client loop order irrelevant to the random choices.
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(n_clients)]
    history = [models.copy()]
    local_history, records = [], []
    sums = np.zeros((n_clients, 4), dtype=float)
    for t in range(1, rounds + 1):
        # Freeze ALL local models before any aggregate is formed.
        local_models = np.stack([
            local_opt(models[k], clients[k].train, steps=local_steps, learning_rate=learning_rate)
            for k in range(n_clients)
        ])
        local_history.append(local_models.copy())
        next_models = np.empty_like(local_models)
        for k in range(n_clients):
            table = RewardTable(
                local_models, k, clients[k].validation, candidates=neighborhoods[k],
                aggregation_weights=aggregation_weights, budget=budget,
            )
            optimal_mask, optimal_reward = table.optimum()
            chosen = ggc(table, rng=streams[k], tolerance=tolerance)
            local_reward = table.reward(0)
            gap = max(0.0, optimal_reward - chosen.reward)
            gain = chosen.reward - local_reward
            sums[k] += [chosen.reward, optimal_reward, gap, gain]
            next_models[k] = table.aggregate(chosen.selected_mask)
            test_residual = clients[k].test.x @ next_models[k] - clients[k].test.y
            audit = table.submodularity_audit(tolerance) if audit_submodularity else None
            records.append({
                "round": t, "client": k, "selected_mask": chosen.selected_mask,
                "optimal_mask": optimal_mask, "ggc_reward": chosen.reward,
                "optimal_reward": optimal_reward, "local_reward": local_reward,
                "gap": gap, "collaboration_gain": gain,
                "mean_reward": sums[k, 0] / t, "mean_optimal_reward": sums[k, 1] / t,
                "mean_gap": sums[k, 2] / t, "mean_collaboration_gain": sums[k, 3] / t,
                "violations": chosen.violations, "visited": chosen.visited,
                "violation_rate": chosen.violation_rate,
                "violation_severity": chosen.violation_severity,
                "global_violation_fraction": audit["fraction"] if audit else np.nan,
                "global_violation_count": audit["violations"] if audit else None,
                "global_checks": audit["checks"] if audit else None,
                "selected_count": len(chosen.selected_peers),
                "stopped_early": chosen.stopped_early,
                "test_reward": float(-0.5 * np.mean(test_residual ** 2)),
            })
        models = next_models
        history.append(models.copy())
    return SimulationResult(records, np.stack(history), np.stack(local_history), neighborhoods)
