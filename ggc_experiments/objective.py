"""Exact subset reward tables for frozen personalized model averages."""

from __future__ import annotations

from itertools import combinations
from typing import Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .data import RegressionData


class RewardTable:
    """Cache negative validation half-MSE for every external-peer subset.

    A subset mask refers to positions in ``candidates``, not global client IDs.
    Self is always included exactly once. Tables retain rewards for *all* masks,
    even if some violate ``budget``; only ``optimum`` restricts to feasible masks.
    Models, data, weights, and computed arrays are copied and made read-only.
    """

    def __init__(
        self,
        models: ArrayLike,
        target: int,
        validation: RegressionData,
        candidates: Iterable[int] | None = None,
        aggregation_weights: ArrayLike | None = None,
        budget: int | None = None,
    ) -> None:
        frozen_models = np.array(models, dtype=np.float64, copy=True)
        if frozen_models.ndim != 2 or not all(frozen_models.shape):
            raise ValueError("models must be a nonempty (n_clients, d) matrix.")
        if not np.isfinite(frozen_models).all():
            raise ValueError("All model parameters must be finite.")
        n_clients, dimension = frozen_models.shape
        if isinstance(target, (bool, np.bool_)) or not isinstance(target, (int, np.integer)):
            raise ValueError("target must be an integer client index.")
        target = int(target)
        if not 0 <= target < n_clients:
            raise ValueError("target must index an existing client.")
        if not isinstance(validation, RegressionData) or validation.x.shape[1] != dimension:
            raise ValueError("Validation features must match the model dimension.")

        if candidates is None:
            candidate_tuple = tuple(index for index in range(n_clients) if index != target)
        else:
            supplied = tuple(candidates)
            if any(isinstance(value, (bool, np.bool_)) or
                   not isinstance(value, (int, np.integer)) for value in supplied):
                raise ValueError("Candidate IDs must be integer client indices.")
            candidate_tuple = tuple(int(value) for value in supplied)
        if len(set(candidate_tuple)) != len(candidate_tuple):
            raise ValueError("Candidate IDs must be unique.")
        if target in candidate_tuple or any(not 0 <= value < n_clients for value in candidate_tuple):
            raise ValueError("Candidates must be valid external clients, excluding self.")
        n_candidates = len(candidate_tuple)
        if n_candidates > 20:
            raise ValueError("Exact subset enumeration is limited to 20 candidates; use six initially.")
        if budget is None:
            budget = n_candidates
        if isinstance(budget, (bool, np.bool_)) or not isinstance(budget, (int, np.integer)):
            raise ValueError("budget must be a nonnegative integer.")
        if budget < 0:
            raise ValueError("budget must be a nonnegative integer.")

        if aggregation_weights is None:
            weights = np.full(n_clients, 1.0 / n_clients, dtype=np.float64)
        else:
            weights = np.array(aggregation_weights, dtype=np.float64, copy=True)
        if weights.shape != (n_clients,) or not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Aggregation weights must be a finite nonnegative client vector.")
        if weights[target] <= 0:
            raise ValueError("The target client's aggregation weight must be positive.")

        self.target = target
        self.candidates = candidate_tuple
        self.budget = int(budget)
        self.n_candidates = n_candidates
        self.full_mask = (1 << n_candidates) - 1
        self.models = frozen_models
        self.aggregation_weights = weights
        self.validation = RegressionData(validation.x, validation.y)
        self._positions = {client: bit for bit, client in enumerate(candidate_tuple)}

        count = 1 << n_candidates
        self.subset_sizes = np.fromiter((mask.bit_count() for mask in range(count)),
                                        dtype=np.int64, count=count)
        self.feasible_masks = np.flatnonzero(self.subset_sizes <= self.budget)
        sums = np.empty((count, dimension), dtype=np.float64)
        masses = np.empty(count, dtype=np.float64)
        sums[0] = weights[target] * frozen_models[target]
        masses[0] = weights[target]
        for mask in range(1, count):
            bit = mask & -mask
            previous = mask ^ bit
            client = candidate_tuple[bit.bit_length() - 1]
            sums[mask] = sums[previous] + weights[client] * frozen_models[client]
            masses[mask] = masses[previous] + weights[client]
        self._aggregates = sums / masses[:, None]

        # Direct residual evaluation avoids cancellation in the expanded
        # quadratic close to an optimum. Chunking keeps temporary storage small.
        self.rewards = np.empty(count, dtype=np.float64)
        for start in range(0, count, 256):
            stop = min(start + 256, count)
            residuals = self.validation.x @ self._aggregates[start:stop].T
            residuals -= self.validation.y[:, None]
            self.rewards[start:stop] = -0.5 * np.mean(residuals * residuals, axis=0)
        if not np.isfinite(self._aggregates).all() or not np.isfinite(self.rewards).all():
            raise FloatingPointError("Nonfinite aggregate or reward; inspect models and weights.")
        for array in (self.models, self.aggregation_weights, self.subset_sizes,
                      self.feasible_masks, self._aggregates, self.rewards):
            array.setflags(write=False)

    def _checked_mask(self, mask: int) -> int:
        if isinstance(mask, (bool, np.bool_)) or not isinstance(mask, (int, np.integer)):
            raise ValueError("A subset mask must be an integer.")
        result = int(mask)
        if not 0 <= result <= self.full_mask:
            raise ValueError("Subset mask is outside this candidate pool.")
        return result

    def reward(self, mask: int) -> float:
        """Return a cached reward, including for masks outside the budget."""

        return float(self.rewards[self._checked_mask(mask)])

    def __getitem__(self, mask: int) -> float:
        return self.reward(mask)

    def aggregate(self, mask: int) -> NDArray[np.float64]:
        """Return a new aggregate vector; the cached snapshot stays unchanged."""

        return self._aggregates[self._checked_mask(mask)].copy()

    def peers(self, mask: int) -> tuple[int, ...]:
        """Decode a local subset mask into external global client IDs."""

        checked = self._checked_mask(mask)
        return tuple(client for bit, client in enumerate(self.candidates) if checked & (1 << bit))

    def mask_of(self, peers: Iterable[int]) -> int:
        """Encode external global IDs, rejecting repeated or unknown clients."""

        result = 0
        seen = set()
        for client in peers:
            if isinstance(client, (bool, np.bool_)) or not isinstance(client, (int, np.integer)):
                raise ValueError("Peer IDs must be integer client indices.")
            client = int(client)
            if client not in self._positions or client in seen:
                raise ValueError("Peers must be unique members of the candidate pool.")
            result |= 1 << self._positions[client]
            seen.add(client)
        return result

    def optimum(self) -> tuple[int, float]:
        """Return exact feasible argmax and reward; break exact ties by size, mask."""

        values = self.rewards[self.feasible_masks]
        maximum = float(np.max(values))
        tied = self.feasible_masks[values == maximum]
        best = min((int(mask) for mask in tied),
                   key=lambda mask: (int(self.subset_sizes[mask]), mask))
        return best, maximum

    def submodularity_audit(self, tolerance: float = 1e-10) -> dict[str, int | float]:
        """Audit all adjacent-context diminishing-return inequalities.

        The slack is ``R(A+i)+R(A+j)-R(A)-R(A+i+j)`` for unordered distinct
        candidate pairs and every A excluding the pair. Negative slack witnesses
        non-submodularity. This audits the whole ground set, independently of
        the selection budget. Six candidates produce 240 checks.

        ``max_violation`` and ``mean_violation`` describe positive violation
        magnitudes among checks below ``-tolerance`` (zero if there are none).
        """

        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative.")
        checks = 0
        magnitudes = []
        for first, second in combinations(range(self.n_candidates), 2):
            first_bit, second_bit = 1 << first, 1 << second
            pair = first_bit | second_bit
            remaining = self.full_mask ^ pair
            context = remaining
            while True:
                slack = (self.rewards[context | first_bit]
                         + self.rewards[context | second_bit]
                         - self.rewards[context] - self.rewards[context | pair])
                checks += 1
                if slack < -tolerance:
                    magnitudes.append(float(-slack))
                if context == 0:
                    break
                context = (context - 1) & remaining
        violations = len(magnitudes)
        return {
            "checks": checks,
            "violations": violations,
            "fraction": violations / checks if checks else 0.0,
            "max_violation": max(magnitudes, default=0.0),
            "mean_violation": float(np.mean(magnitudes)) if magnitudes else 0.0,
        }
