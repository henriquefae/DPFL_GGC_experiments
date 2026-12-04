"""Small, reproducible experiments on DPFL collaborator selection."""

from .data import ClientData, RegressionData, make_regression_clients, local_opt, warmup_models
from .objective import RewardTable
from .selection import DecisionTrace, GGCResult, ggc
from .experiments import (
    FrozenExperiment,
    SimulationResult,
    SweepResult,
    heterogeneity_sweep,
    run_frozen,
    simulate_dpfl,
    summarize_frozen,
    validation_shift_sweep,
)

__all__ = [
    "ClientData", "RegressionData", "RewardTable", "DecisionTrace", "GGCResult",
    "FrozenExperiment", "SimulationResult", "SweepResult", "ggc", "local_opt",
    "make_regression_clients", "warmup_models", "run_frozen", "summarize_frozen",
    "validation_shift_sweep", "heterogeneity_sweep", "simulate_dpfl",
]
