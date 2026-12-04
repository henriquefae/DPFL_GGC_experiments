"""Numerical checks for the experiment tools, runnable with unittest discovery.

These tests use direct predictions and tiny exact examples as independent
references, rather than reproducing the tools' cached reward calculations.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
import sys
import unittest

import numpy as np


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))

from ggc_experiments.data import (  # noqa: E402
    RegressionData,
    local_opt,
    make_regression_clients,
    validation_shift,
    warmup_models,
)
from ggc_experiments.objective import RewardTable  # noqa: E402
from ggc_experiments.selection import ggc  # noqa: E402


def direct_reward(
    models: np.ndarray,
    target: int,
    peers: tuple[int, ...],
    weights: np.ndarray,
    validation: RegressionData,
) -> float:
    """Independent reference based on the actual validation residuals."""
    clients = [target, *peers]
    average = np.average(models[clients], axis=0, weights=weights[clients])
    residuals = validation.x @ average - validation.y
    return -float(np.mean(residuals**2) / 2)


class RewardTableTests(unittest.TestCase):
    def test_all_cached_rewards_match_direct_predictions_with_unequal_weights(self):
        rng = np.random.default_rng(108)
        models = np.array([[2.0, -1.0], [-1.0, 3.0], [0.5, 2.0], [4.0, -2.0]])
        weights = np.array([2.0, 1.0, 3.0, 4.0])
        x = rng.normal(size=(31, 2))
        validation = RegressionData(x, x @ np.array([0.75, -0.5]) + rng.normal(size=31))
        candidates = (3, 0, 1)
        table = RewardTable(
            models,
            target=2,
            validation=validation,
            candidates=candidates,
            aggregation_weights=weights,
        )

        for mask in range(1 << len(candidates)):
            peers = tuple(client for bit, client in enumerate(candidates) if mask & (1 << bit))
            with self.subTest(mask=mask):
                self.assertEqual(table.peers(mask), peers)
                self.assertAlmostEqual(
                    table.reward(mask), direct_reward(models, 2, peers, weights, validation), places=11
                )
                clients = [2, *peers]
                np.testing.assert_allclose(
                    table.aggregate(mask),
                    np.average(models[clients], axis=0, weights=weights[clients]),
                    rtol=1e-12,
                    atol=1e-12,
                )

    def test_self_is_included_even_for_empty_peer_set(self):
        validation = RegressionData(np.array([[1.0], [2.0]]), np.zeros(2))
        table = RewardTable(np.array([[3.0], [10.0]]), target=0, validation=validation)
        np.testing.assert_array_equal(table.aggregate(0), np.array([3.0]))
        self.assertAlmostEqual(table.reward(0), -(3.0**2 + 6.0**2) / 4)

    def test_optimum_uses_same_budget_and_includes_empty_set(self):
        # With one peer allowed, peer 1 makes the average exactly equal to y=1.
        validation = RegressionData(np.ones((1, 1)), np.ones(1))
        models = np.array([[0.0], [2.0], [4.0]])
        table = RewardTable(models, target=0, validation=validation, budget=1)
        mask, value = table.optimum()
        self.assertEqual(table.peers(mask), (1,))
        self.assertAlmostEqual(value, 0.0)
        self.assertTrue(all(int(m).bit_count() <= 1 for m in table.feasible_masks))

        # If self is already perfect, selecting nobody is a valid optimum.
        zero_validation = RegressionData(np.ones((1, 1)), np.zeros(1))
        table = RewardTable(models, target=0, validation=zero_validation, budget=1)
        mask, value = table.optimum()
        self.assertEqual(mask, 0)
        self.assertAlmostEqual(value, 0.0)

    def test_zero_budget_has_only_local_model_as_feasible_optimum(self):
        validation = RegressionData(np.ones((1, 1)), np.ones(1))
        table = RewardTable(np.array([[0.0], [2.0]]), 0, validation, budget=0)
        mask, value = table.optimum()
        self.assertEqual(mask, 0)
        self.assertAlmostEqual(value, -0.5)
        np.testing.assert_array_equal(table.feasible_masks, [0])

    def test_snapshot_is_independent_of_caller_array_mutations(self):
        models = np.array([[0.0], [2.0]])
        x = np.array([[1.0], [2.0]])
        y = np.array([1.0, 2.0])
        weights = np.array([1.0, 3.0])
        table = RewardTable(models, 0, RegressionData(x, y), aggregation_weights=weights)
        expected_rewards = table.rewards.copy()
        expected_average = table.aggregate(1).copy()
        models[:] = 99.0
        x[:] = -50.0
        y[:] = 100.0
        weights[:] = 1.0
        np.testing.assert_array_equal(table.rewards, expected_rewards)
        np.testing.assert_array_equal(table.aggregate(1), expected_average)

    def test_all_global_submodularity_checks_are_counted(self):
        rng = np.random.default_rng(7)
        models = rng.normal(size=(7, 2))
        data = RegressionData(rng.normal(size=(12, 2)), rng.normal(size=12))
        table = RewardTable(models, 0, data)
        audit = table.submodularity_audit()
        self.assertEqual(audit["checks"], 240)  # choose(6,2) * 2**(6-2)
        self.assertGreaterEqual(audit["fraction"], 0)
        self.assertLessEqual(audit["fraction"], 1)

    def test_empty_candidate_pool_is_well_defined(self):
        data = RegressionData(np.ones((2, 1)), np.zeros(2))
        table = RewardTable(np.array([[0.0], [1.0]]), 0, data, candidates=[])
        self.assertEqual(table.optimum(), (0, 0.0))
        self.assertEqual(table.submodularity_audit()["checks"], 0)


class SelectionTests(unittest.TestCase):
    @staticmethod
    def cancellation_table():
        return RewardTable(
            np.array([[0.0], [1.0], [-1.0]]),
            target=0,
            validation=RegressionData(np.ones((1, 1)), np.zeros(1)),
        )

    def test_exact_cancellation_counterexample_and_raw_gains(self):
        table = self.cancellation_table()
        np.testing.assert_allclose(table.rewards, [0.0, -0.125, -0.125, 0.0], atol=1e-15)
        result = ggc(table, seed=3, order=[1, 2])
        first = result.decisions[0]
        self.assertAlmostEqual(first.raw_add, -0.125)
        self.assertAlmostEqual(first.raw_remove, -0.125)
        self.assertAlmostEqual(first.raw_add + first.raw_remove, -0.25)
        self.assertTrue(first.violation)
        self.assertEqual(first.acceptance_probability, 1.0)
        self.assertTrue(first.accepted)  # Both clipped gains are zero: use p=1.
        self.assertEqual(result.selected_peers, (1, 2))
        self.assertAlmostEqual(result.reward, 0.0)
        self.assertEqual(result.violations, 1)
        self.assertEqual(result.visited, 2)
        self.assertAlmostEqual(result.violation_rate, 0.5)
        self.assertAlmostEqual(result.violation_severity, 0.25)

        audit = table.submodularity_audit()
        self.assertEqual(audit["checks"], 1)
        self.assertEqual(audit["violations"], 1)
        self.assertAlmostEqual(audit["max_violation"], 0.25)

    def test_processing_all_candidates_closes_the_two_sets(self):
        table = self.cancellation_table()
        for seed in range(12):
            with self.subTest(seed=seed):
                result = ggc(table, seed=seed)
                self.assertEqual(result.visited, 2)
                self.assertEqual(result.final_x, result.final_y)
                self.assertFalse(result.stopped_early)

    def test_active_budget_stops_selection_before_remaining_candidate(self):
        table = RewardTable(
            np.array([[0.0], [2.0], [4.0]]),
            0,
            RegressionData(np.ones((1, 1)), np.ones(1)),
            budget=1,
        )
        result = ggc(table, seed=9, order=[1, 2])
        self.assertEqual(result.selected_peers, (1,))
        self.assertEqual(result.visited, 1)
        self.assertTrue(result.stopped_early)
        self.assertNotEqual(result.final_x, result.final_y)

    def test_zero_budget_does_not_visit_candidates(self):
        table = RewardTable(
            np.array([[0.0], [2.0], [4.0]]),
            0,
            RegressionData(np.ones((1, 1)), np.ones(1)),
            budget=0,
        )
        result = ggc(table, seed=2)
        self.assertEqual(result.selected_mask, 0)
        self.assertEqual(result.visited, 0)
        self.assertEqual(result.violations, 0)
        self.assertEqual(result.reward, table.reward(0))

    def test_same_seed_reproduces_order_and_decisions(self):
        rng = np.random.default_rng(5)
        table = RewardTable(
            rng.normal(size=(7, 2)),
            0,
            RegressionData(rng.normal(size=(20, 2)), rng.normal(size=20)),
        )
        before = table.models.copy()
        first = ggc(table, seed=456)
        second = ggc(table, seed=456)
        self.assertEqual(dataclasses.asdict(first), dataclasses.asdict(second))
        np.testing.assert_array_equal(table.models, before)

    def test_tolerance_changes_diagnostic_not_selection(self):
        table = self.cancellation_table()
        strict = ggc(table, seed=2, order=[1, 2], tolerance=1e-10)
        loose = ggc(table, seed=2, order=[1, 2], tolerance=1.0)
        self.assertEqual(strict.selected_mask, loose.selected_mask)
        self.assertEqual(strict.violations, 1)
        self.assertEqual(loose.violations, 0)


class DataAndLocalOptimizationTests(unittest.TestCase):
    def test_one_local_step_reduces_direct_validation_formula_on_training_data(self):
        data = RegressionData(
            np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 1.0]]),
            np.array([1.0, -2.0, -1.0, -3.0]),
        )
        initial = np.array([3.0, 2.0])
        before = initial.copy()
        optimized = local_opt(initial, data, steps=5, learning_rate=0.1)
        old_loss = np.mean((data.x @ initial - data.y) ** 2) / 2
        new_loss = np.mean((data.x @ optimized - data.y) ** 2) / 2
        self.assertLess(new_loss, old_loss)
        np.testing.assert_array_equal(initial, before)

    def test_heterogeneity_sweep_reuses_feature_and_noise_draws(self):
        kwargs = dict(n_clients=4, n_train=12, n_validation=13, n_test=14, seed=17)
        homogeneous = make_regression_clients(heterogeneity=0.0, **kwargs)
        heterogeneous = make_regression_clients(heterogeneity=1.5, **kwargs)
        np.testing.assert_array_equal(homogeneous[0].theta, heterogeneous[0].theta)
        self.assertFalse(np.allclose(homogeneous[1].theta, heterogeneous[1].theta))
        for first, second in zip(homogeneous, heterogeneous):
            for split in ("train", "validation", "test"):
                a, b = getattr(first, split), getattr(second, split)
                np.testing.assert_array_equal(a.x, b.x)
                np.testing.assert_allclose(
                    a.y - a.x @ first.theta,
                    b.y - b.x @ second.theta,
                    rtol=0,
                    atol=1e-14,
                )

    def test_validation_shift_preserves_features_and_residual_noise(self):
        theta = np.array([1.0, -1.0])
        direction = np.array([0.5, 2.0])
        x = np.array([[1.0, 2.0], [-1.0, 0.5], [2.0, -1.0]])
        noise = np.array([0.1, -0.2, 0.05])
        original = RegressionData(x.copy(), x @ theta + noise)
        shifted = validation_shift(original, theta, shift=0.75, direction=direction)
        np.testing.assert_array_equal(shifted.x, x)
        np.testing.assert_allclose(shifted.y - shifted.x @ (theta + 0.75 * direction), noise)
        np.testing.assert_allclose(original.y, x @ theta + noise)

    def test_warmup_keeps_the_shared_initialization_unchanged(self):
        clients = make_regression_clients(n_clients=3, n_train=15, n_validation=10, n_test=10)
        initial = np.array([0.2, -0.1])
        weights = warmup_models(clients, initial_weights=initial, steps=3, learning_rate=0.05)
        self.assertEqual(weights.shape, (3, 2))
        np.testing.assert_array_equal(initial, [0.2, -0.1])
        self.assertFalse(np.allclose(weights[0], weights[1]))


class ExperimentProtocolTests(unittest.TestCase):
    def test_one_round_uses_one_shared_preaggregation_snapshot(self):
        from ggc_experiments.experiments import simulate_dpfl

        clients = make_regression_clients(
            n_clients=3, n_train=15, n_validation=17, n_test=13, seed=29
        )
        initial = np.array([[1.0, 0.0], [-1.0, 2.0], [0.0, -1.0]])
        unchanged_initial = initial.copy()
        # Independently prepare ALL local updates before evaluating any peer set.
        local_snapshot = np.stack(
            [local_opt(initial[k], client.train, steps=2, learning_rate=0.05)
             for k, client in enumerate(clients)]
        )
        simulation = simulate_dpfl(
            clients,
            rounds=1,
            local_steps=2,
            learning_rate=0.05,
            initial_models=initial,
            seed=81,
        )
        np.testing.assert_array_equal(initial, unchanged_initial)
        np.testing.assert_allclose(simulation.model_history[0], initial)
        np.testing.assert_allclose(simulation.local_history[0], local_snapshot)
        weights = np.ones(3)
        for k, client in enumerate(clients):
            record = next(row for row in simulation.records if row["client"] == k)
            candidates = tuple(simulation.neighborhoods[k])
            peers = tuple(
                candidate for bit, candidate in enumerate(candidates)
                if record["selected_mask"] & (1 << bit)
            )
            expected_next = np.mean(local_snapshot[[k, *peers]], axis=0)
            np.testing.assert_allclose(simulation.model_history[1, k], expected_next)
            self.assertAlmostEqual(
                record["ggc_reward"],
                direct_reward(local_snapshot, k, peers, weights, client.validation),
                places=11,
            )
            # Enumerate independently using direct validation predictions.
            all_values = []
            for mask in range(1 << len(candidates)):
                subset = tuple(
                    candidate for bit, candidate in enumerate(candidates) if mask & (1 << bit)
                )
                all_values.append(direct_reward(local_snapshot, k, subset, weights, client.validation))
            self.assertAlmostEqual(record["optimal_reward"], max(all_values), places=11)
            self.assertAlmostEqual(record["gap"], max(all_values) - record["ggc_reward"], places=11)
            self.assertGreaterEqual(record["gap"], -1e-12)

    def test_frozen_restarts_never_change_models_or_oracle(self):
        from ggc_experiments.experiments import run_frozen

        rng = np.random.default_rng(16)
        models = rng.normal(size=(4, 2))
        data = RegressionData(rng.normal(size=(19, 2)), rng.normal(size=19))
        table = RewardTable(models, target=0, validation=data)
        snapshot = table.models.copy()
        _, oracle = table.optimum()
        results = run_frozen(table, restarts=12, seed=21)
        np.testing.assert_array_equal(table.models, snapshot)
        self.assertEqual(len(results.records), 12)
        for row in results.records:
            self.assertAlmostEqual(row["optimal_reward"], oracle)
            self.assertAlmostEqual(row["reward"], table.reward(row["selected_mask"]))
            self.assertGreaterEqual(row["gap"], -1e-12)


if __name__ == "__main__":
    unittest.main()
