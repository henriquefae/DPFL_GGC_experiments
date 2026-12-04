"""Controlled two-feature regression data and full-batch local optimization.

Each random data draw is independent of the heterogeneity parameter. Reusing a
seed therefore preserves features and label-noise draws across that sweep.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]


def _integer(value: int, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer.")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return result


def _readonly(array: ArrayLike) -> FloatArray:
    result = np.array(array, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class RegressionData:
    """One immutable, nonempty regression split with ``x.shape == (n, d)``."""

    x: FloatArray
    y: FloatArray

    def __post_init__(self) -> None:
        x = _readonly(self.x)
        y = _readonly(self.y)
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError("x must be a nonempty two-dimensional feature matrix.")
        if y.ndim != 1 or y.shape[0] != x.shape[0]:
            raise ValueError("y must be a vector with one value per feature row.")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Regression data must contain only finite numbers.")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)


@dataclass(frozen=True)
class ClientData:
    """Independent training, validation, and test splits for one client task."""

    train: RegressionData
    validation: RegressionData
    test: RegressionData
    theta: FloatArray

    def __post_init__(self) -> None:
        if not all(isinstance(part, RegressionData) for part in
                   (self.train, self.validation, self.test)):
            raise ValueError("Client splits must be RegressionData instances.")
        dimensions = {part.x.shape[1] for part in
                      (self.train, self.validation, self.test)}
        if len(dimensions) != 1:
            raise ValueError("All client splits must have the same feature count.")
        theta = _readonly(self.theta)
        if theta.shape != (self.train.x.shape[1],) or not np.isfinite(theta).all():
            raise ValueError("theta must be a finite vector matching the feature count.")
        object.__setattr__(self, "theta", theta)


def make_regression_clients(
    n_clients: int = 7,
    n_train: int = 200,
    n_validation: int = 500,
    n_test: int = 500,
    heterogeneity: float = 1.0,
    noise_std: float = 0.1,
    seed: int = 42,
    focus_client: int = 0,
) -> list[ClientData]:
    """Generate ``y = x @ theta_i + noise`` with ``x ~ N(0, I_2)``.

    The focus client always has ``theta = [1, 1]``. The other clients have
    ``theta_i = [1, 1] + heterogeneity * delta_i``, with unit directions equally
    spaced around the circle. All splits are drawn independently. At a fixed
    seed and fixed dimensions, changing heterogeneity leaves features and the
    underlying additive noise unchanged, including the focus client's labels.
    """

    n_clients = _integer(n_clients, "n_clients", minimum=1)
    sizes = [
        _integer(n_train, "n_train", minimum=1),
        _integer(n_validation, "n_validation", minimum=1),
        _integer(n_test, "n_test", minimum=1),
    ]
    focus_client = _integer(focus_client, "focus_client")
    if focus_client >= n_clients:
        raise ValueError("focus_client must index an existing client.")
    if not np.isfinite(heterogeneity) or heterogeneity < 0:
        raise ValueError("heterogeneity must be finite and nonnegative.")
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be finite and nonnegative.")

    generator = np.random.default_rng(seed)
    directions = np.zeros((n_clients, 2), dtype=np.float64)
    others = [client for client in range(n_clients) if client != focus_client]
    if others:
        angles = np.arange(len(others)) * 2.0 * np.pi / len(others)
        directions[others] = np.column_stack((np.cos(angles), np.sin(angles)))
    parameters = np.ones((n_clients, 2)) + float(heterogeneity) * directions

    clients = []
    for theta in parameters:
        splits = []
        for size in sizes:
            x = generator.normal(size=(size, 2))
            noise = generator.normal(scale=noise_std, size=size)
            splits.append(RegressionData(x, x @ theta + noise))
        clients.append(ClientData(*splits, theta=theta))
    return clients


def local_opt(
    weights: ArrayLike,
    data: RegressionData,
    steps: int = 5,
    learning_rate: float = 0.05,
) -> FloatArray:
    """Return a new parameter vector after gradient steps on training half-MSE.

    No input model or data array is modified. The objective is
    ``||x @ w - y||^2 / (2 * n)``; there is no intercept or regularization.
    """

    steps = _integer(steps, "steps")
    if not isinstance(data, RegressionData):
        raise ValueError("data must be a RegressionData instance.")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and strictly positive.")
    result = np.array(weights, dtype=np.float64, copy=True)
    if result.shape != (data.x.shape[1],) or not np.isfinite(result).all():
        raise ValueError("weights must be a finite vector matching the feature count.")
    for _ in range(steps):
        residual = data.x @ result - data.y
        result -= learning_rate * (data.x.T @ residual) / len(data.y)
        if not np.isfinite(result).all():
            raise FloatingPointError("Local optimization diverged; reduce the learning rate.")
    return result


def warmup_models(
    clients: Sequence[ClientData],
    steps: int = 5,
    learning_rate: float = 0.05,
    initial_weights: ArrayLike | None = None,
) -> FloatArray:
    """Warm up each client from a shared zero vector, or supplied parameters.

    ``initial_weights`` may be one shared ``(d,)`` vector or a separate
    ``(n_clients, d)`` matrix. The supplied initialization is never mutated.
    """

    if not clients:
        raise ValueError("At least one client is required.")
    dimension = clients[0].train.x.shape[1]
    if any(client.train.x.shape[1] != dimension for client in clients):
        raise ValueError("All clients must use the same feature coordinates.")
    if initial_weights is None:
        initial = np.zeros((len(clients), dimension), dtype=np.float64)
    else:
        supplied = np.asarray(initial_weights, dtype=np.float64)
        if supplied.shape == (dimension,):
            initial = np.broadcast_to(supplied, (len(clients), dimension)).copy()
        elif supplied.shape == (len(clients), dimension):
            initial = supplied.copy()
        else:
            raise ValueError("initial_weights must have shape (d,) or (n_clients, d).")
    return np.stack([
        local_opt(initial[index], client.train, steps, learning_rate)
        for index, client in enumerate(clients)
    ])


def validation_shift(
    data: RegressionData,
    base_theta: ArrayLike,
    shift: float,
    direction: ArrayLike | None = None,
) -> RegressionData:
    """Change a validation target while retaining its features and noise.

    The returned labels are ``x @ (base_theta + shift * direction) + residual``,
    where ``residual = y - x @ base_theta``. This is target-distribution
    sensitivity, not a change to the frozen peer models or training data.
    """

    if not isinstance(data, RegressionData):
        raise ValueError("data must be a RegressionData instance.")
    base = np.asarray(base_theta, dtype=np.float64)
    if direction is None:
        vector = np.zeros(data.x.shape[1], dtype=np.float64)
        vector[0] = 1.0
    else:
        vector = np.asarray(direction, dtype=np.float64)
    expected_shape = (data.x.shape[1],)
    if base.shape != expected_shape or vector.shape != expected_shape:
        raise ValueError("base_theta and direction must match the feature count.")
    if not np.isfinite(base).all() or not np.isfinite(vector).all() or not np.isfinite(shift):
        raise ValueError("Shift parameters must be finite.")
    return RegressionData(data.x, data.y + float(shift) * (data.x @ vector))
