"""Greedy and batched collaborator selection for frozen neural-network models.

External peer sets are frozensets of client IDs; self is always included in
the averaged model. Rewards and raw gains are computed before any clipping.
"""

from itertools import combinations

import numpy as np
import torch

from tools import aggregate


def _candidates(models, target, candidates):
    if not isinstance(target, (int, np.integer)) or not 0 <= target < len(models):
        raise ValueError("target must be a valid client ID")
    peers = list(range(len(models))) if candidates is None else list(candidates)
    if candidates is None:
        peers.remove(target)
    if len(set(peers)) != len(peers) or any(
        not isinstance(j, (int, np.integer)) or not 0 <= j < len(models) or j == target
        for j in peers
    ):
        raise ValueError("candidates must be distinct external client IDs")
    return tuple(sorted(int(j) for j in peers))


def _settings(candidates, budget, seed, tolerance):
    budget = len(candidates) if budget is None else budget
    if not isinstance(budget, (int, np.integer)) or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    rng = np.random.default_rng(seed)
    order = tuple(int(j) for j in rng.permutation(sorted(candidates)))
    return int(budget), rng, order


def _choose(value, candidates, budget, seed, tolerance):
    """The common two-set rule; value accepts an external peer frozenset."""
    budget, rng, order = _settings(candidates, budget, seed, tolerance)
    x, y = frozenset(), frozenset(candidates)
    violations = 0
    for j in order:
        if len(x) >= budget:
            break
        raw_add = value(x | {j}) - value(x)
        raw_remove = value(y - {j}) - value(y)
        violations += int(raw_add + raw_remove < -tolerance)
        a, b = max(raw_add, 0.0), max(raw_remove, 0.0)
        probability = a / (a + b) if a + b > 0 else 1.0
        if rng.random() < probability:
            x = x | {j}
        else:
            y = y - {j}
    return x, violations


def ggc(models, target, validation_reward, candidates=None, budget=None,
        seed=0, tolerance=1e-12):
    """Run GGC on frozen model vectors, caching evaluated subset rewards.

    The budget counts accepted external peers. A reached cap stops the whole
    selection. One acceptance draw is consumed per visited candidate, including
    deterministic decisions. The input vectors are not modified.
    """
    peers = _candidates(models, target, candidates)
    rewards = {}

    def value(subset):
        if subset not in rewards:
            rewards[subset] = float(validation_reward(aggregate(models, target, subset)))
        return rewards[subset]

    return _choose(value, peers, budget, seed, tolerance)


def ggc_from_table(rewards, candidates, seed=0, tolerance=1e-12, budget=None):
    """Repeat GGC cheaply on a previously evaluated frozen reward table.

    The table must include every subset of candidates, including the empty set.
    This performs exactly the same selection rule as ggc, without NN forwards.
    """
    peers = tuple(sorted(candidates))
    if len(set(peers)) != len(peers):
        raise ValueError("candidates must be distinct")
    return _choose(rewards.__getitem__, peers, budget, seed, tolerance)


def exact_opt(models, target, validation_reward, candidates, budget=None):
    """Return (best feasible subset, its reward, all subset rewards).

    OPT respects the external-peer budget; None makes every subset feasible.
    The returned cache still evaluates every subset, including those outside
    the cap, because GGC queries upper sets that may be infeasible as outputs.
    Nine peers and budget three require 512 reward evaluations but admit only
    130 feasible output sets. Empty is first, so ties prefer smaller subsets.
    """
    peers = _candidates(models, target, candidates)
    if budget is not None and (
        isinstance(budget, (bool, np.bool_))
        or not isinstance(budget, (int, np.integer)) or budget < 0
    ):
        raise ValueError("budget must be a nonnegative integer or None")
    limit = len(peers) if budget is None else int(budget)
    rewards = {}
    for size in range(len(peers) + 1):
        for group in combinations(peers, size):
            subset = frozenset(group)
            rewards[subset] = float(validation_reward(aggregate(models, target, subset)))
    feasible = (subset for subset in rewards if len(subset) <= limit)
    best = max(feasible, key=rewards.get)
    return best, rewards[best], rewards


def bggc(models, target, validation_reward, budget=3, seed=0, tolerance=1e-12):
    """Run equal-weight BGGC in actual batches of at most budget peer vectors.

    Phase one accumulates the initial upper-set sum. Phase two receives models
    again in the seeded shuffled order and makes GGC's sequential decisions.
    Running sums use float64; averages are cast to the target vector's dtype,
    matching tools.aggregate before validation evaluation.

    Communication counters simulate per-client transfers and batch sizes. The
    global models list stores the simulated clients' states: these counters do
    not claim that the Python process holds only budget model vectors in total.
    """
    peers = _candidates(models, target, None)
    budget, rng, order = _settings(peers, budget, seed, tolerance)
    if budget < 1:
        raise ValueError("BGGC requires a positive batch/selection budget")
    dtype = models[target].dtype
    sum_x = models[target].detach().to(dtype=torch.float64, device="cpu").clone()
    sum_y = sum_x.clone()
    received = first_batches = second_batches = max_batch = 0

    def receive(indices):
        return [
            (j, models[j].detach().to(dtype=torch.float64, device="cpu").clone())
            for j in indices
        ]

    for start in range(0, len(peers), budget):
        batch = receive(peers[start:start + budget])
        first_batches += 1
        received += len(batch)
        max_batch = max(max_batch, len(batch))
        for _, vector in batch:
            sum_y.add_(vector)
        del batch, vector

    x, y = frozenset(), frozenset(peers)
    rewards = {}
    violations = 0

    def value(subset, total, count):
        if subset not in rewards:
            average = (total / count).to(dtype=dtype)
            rewards[subset] = float(validation_reward(average))
        return rewards[subset]

    for start in range(0, len(order), budget):
        if len(x) >= budget:
            break
        batch = receive(order[start:start + budget])
        second_batches += 1
        received += len(batch)
        max_batch = max(max_batch, len(batch))
        for j, vector in batch:
            if len(x) >= budget:
                break
            count_x, count_y = 1 + len(x), 1 + len(y)
            raw_add = (
                value(x | {j}, sum_x + vector, count_x + 1)
                - value(x, sum_x, count_x)
            )
            raw_remove = (
                value(y - {j}, sum_y - vector, count_y - 1)
                - value(y, sum_y, count_y)
            )
            violations += int(raw_add + raw_remove < -tolerance)
            a, b = max(raw_add, 0.0), max(raw_remove, 0.0)
            probability = a / (a + b) if a + b > 0 else 1.0
            if rng.random() < probability:
                x = x | {j}
                sum_x.add_(vector)
            else:
                y = y - {j}
                sum_y.sub_(vector)
        del batch, vector

    return {
        "selected": x, "violations": violations,
        "batches_first_pass": first_batches,
        "batches_second_pass": second_batches,
        "models_received": received, "max_batch": max_batch,
    }
