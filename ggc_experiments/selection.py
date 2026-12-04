"""Randomized GGC with raw marginal-gain diagnostics.

Sets are integer masks over external peers. The target client's own model is
always included by :class:`RewardTable`, so it never consumes an external-peer
budget slot and cannot be removed by the selection procedure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable

import numpy as np

if TYPE_CHECKING:
    from .objective import RewardTable


@dataclass(frozen=True)
class DecisionTrace:
    """One examined candidate; ``position`` is one-based in the global order.

    ``violation_magnitude`` is ``-(raw_add + raw_remove)`` only when the
    tolerance-based violation criterion is met, and zero otherwise.
    """

    position: int
    client: int
    mask_x_before: int
    mask_y_before: int
    raw_add: float
    raw_remove: float
    clipped_add: float
    clipped_remove: float
    acceptance_probability: float
    uniform_draw: float
    accepted: bool
    violation: bool
    violation_magnitude: float

    @property
    def raw_sum(self) -> float:
        """Sum whose negativity witnesses a diminishing-returns violation."""
        return self.raw_add + self.raw_remove


@dataclass(frozen=True)
class GGCResult:
    """Selection and diagnostics for one independent GGC invocation.

    ``violation_severity`` sums witnessed negative raw-sum magnitudes; it is
    not a count. ``order`` contains every candidate, including any candidates
    left unvisited after an active budget stop. ``final_x`` equals the returned
    mask, while ``final_y`` retains accepted and still-undecided candidates.
    """

    selected_mask: int
    selected_peers: tuple[int, ...]
    reward: float
    visited: int
    violations: int
    violation_rate: float
    violation_severity: float
    order: tuple[int, ...]
    decisions: list[DecisionTrace]
    final_x: int
    final_y: int
    stopped_early: bool


def ggc(
    table: RewardTable,
    seed: int | np.random.SeedSequence | None = None,
    rng: np.random.Generator | None = None,
    order: Iterable[int] | None = None,
    tolerance: float = 1e-10,
) -> GGCResult:
    """Run GGC once without modifying any models or cached rewards.

    Parameters
    ----------
    table:
        Frozen reward table. Integer masks refer to ``table.candidates`` in
        their stored order; an explicit ``order`` instead uses global client
        IDs. Both OPT and this routine must use this same table and budget.
    seed, rng:
        Provide at most one. A supplied generator is consumed by the shuffle
        and acceptance decisions. Explicit candidate orders skip the shuffle.
    order:
        Optional permutation containing every candidate exactly once.
    tolerance:
        Absolute reward tolerance. Count a witness when the sum of *unclipped*
        gains is strictly less than ``-tolerance``. This threshold affects
        diagnostics only; clipping and acceptance use the unmodified gains.

    Notes
    -----
    The probability is one when both clipped gains are zero, as specified by
    DPFL. Exactly one uniform variate is drawn for each visited candidate,
    including deterministic decisions. A budget stop terminates the whole
    invocation, not merely a batch. A zero budget returns the empty external
    set without examining a candidate; its witnessed violation rate is zero.
    """
    if seed is not None and rng is not None:
        raise ValueError("Provide either seed or rng, not both.")
    if rng is not None and not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator.")
    try:
        tolerance = float(tolerance)
    except (TypeError, ValueError) as exc:
        raise ValueError("tolerance must be a finite nonnegative number.") from exc
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be a finite nonnegative number.")

    candidates = tuple(table.candidates)
    if len(candidates) != len(set(candidates)):
        raise ValueError("The reward table contains duplicate candidates.")
    if len(candidates) != table.n_candidates:
        raise ValueError("Candidate count does not match the reward table.")
    if not isinstance(table.budget, (int, np.integer)) or table.budget < 0:
        raise ValueError("The external-peer budget must be a nonnegative integer.")

    generator = rng if rng is not None else np.random.default_rng(seed)
    if order is None:
        candidate_order = tuple(int(j) for j in generator.permutation(candidates))
    else:
        supplied_order = tuple(order)
        if any(
            not isinstance(j, (int, np.integer)) or isinstance(j, (bool, np.bool_))
            for j in supplied_order
        ):
            raise ValueError("order must contain integer client IDs.")
        candidate_order = tuple(int(j) for j in supplied_order)
        if (
            len(candidate_order) != len(candidates)
            or len(set(candidate_order)) != len(candidate_order)
            or set(candidate_order) != set(candidates)
        ):
            raise ValueError("order must be a permutation of all candidate client IDs.")

    bit_for_client = {client: 1 << index for index, client in enumerate(candidates)}
    x_mask = 0
    y_mask = int(table.full_mask)
    decisions: list[DecisionTrace] = []

    for position, client in enumerate(candidate_order, start=1):
        if x_mask.bit_count() >= table.budget:
            break

        bit = bit_for_client[client]
        raw_add = float(table.reward(x_mask | bit) - table.reward(x_mask))
        raw_remove = float(table.reward(y_mask & ~bit) - table.reward(y_mask))
        if not np.isfinite(raw_add) or not np.isfinite(raw_remove):
            raise ValueError("GGC requires finite reward-table marginal gains.")

        clipped_add = max(raw_add, 0.0)
        clipped_remove = max(raw_remove, 0.0)
        denominator = clipped_add + clipped_remove
        probability = clipped_add / denominator if denominator > 0 else 1.0
        uniform_draw = float(generator.random())
        accepted = bool(uniform_draw < probability)
        raw_sum = raw_add + raw_remove
        violation = bool(raw_sum < -tolerance)

        decisions.append(
            DecisionTrace(
                position=position,
                client=int(client),
                mask_x_before=x_mask,
                mask_y_before=y_mask,
                raw_add=raw_add,
                raw_remove=raw_remove,
                clipped_add=clipped_add,
                clipped_remove=clipped_remove,
                acceptance_probability=float(probability),
                uniform_draw=uniform_draw,
                accepted=accepted,
                violation=violation,
                violation_magnitude=float(-raw_sum if violation else 0.0),
            )
        )

        if accepted:
            x_mask |= bit
        else:
            y_mask &= ~bit

    visited = len(decisions)
    violations = sum(decision.violation for decision in decisions)
    return GGCResult(
        selected_mask=x_mask,
        selected_peers=tuple(table.peers(x_mask)),
        reward=float(table.reward(x_mask)),
        visited=visited,
        violations=int(violations),
        violation_rate=float(violations / visited if visited else 0.0),
        violation_severity=float(sum(d.violation_magnitude for d in decisions)),
        order=candidate_order,
        decisions=decisions,
        final_x=x_mask,
        final_y=y_mask,
        stopped_early=visited < len(candidate_order),
    )
