"""Focused numerical checks for the MNIST 3-versus-8 GGC experiments.

Run from this project with: python -m unittest discover -s tests -v
"""

from itertools import combinations
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.utils import vector_to_parameters

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import tools
from selection import bggc, exact_opt, ggc
from experiments import frozen_experiment, dpfl_experiment

torch.set_num_threads(2)


def tiny_data(n=8, seed=0):
    generator = torch.Generator().manual_seed(seed)
    images = torch.rand((n, 1, 28, 28), generator=generator)
    labels = torch.randint(0, 2, (n,), generator=generator)
    return images, labels


def independent_reward(weights, validation):
    """Load a separate network and count actual prediction errors."""
    model = tools.SmallCNN()
    vector_to_parameters(weights.float().clone(), model.parameters())
    model.eval()
    images, labels = validation
    with torch.no_grad():
        predictions = model(images).argmax(dim=1)
    return -float((predictions != labels).sum()) / len(labels)


def independent_average(models, target, peers):
    """Explicit equal-weight parameter average, with self present once."""
    indices = sorted({target, *peers})
    return torch.stack([models[i].double() for i in indices]).mean(dim=0).float()


class MNISTExperimentTests(unittest.TestCase):
    def test_cnn_has_two_logits_and_reward_counts_prediction_errors(self):
        validation = tiny_data(n=7, seed=11)
        weights = tools.new_weights(seed=12)
        model = tools.SmallCNN()
        vector_to_parameters(weights.clone(), model.parameters())
        self.assertEqual(tuple(model(validation[0]).shape), (7, 2))
        value = tools.make_reward(validation)(weights)
        self.assertAlmostEqual(value, independent_reward(weights, validation), places=12)
        self.assertGreaterEqual(value, -1.0)
        self.assertLessEqual(value, 0.0)
        self.assertAlmostEqual(-value * 7, round(-value * 7), places=12)

    def test_local_optimization_returns_new_reproducible_parameters(self):
        initial = tools.new_weights(seed=21)
        original = initial.clone()
        train = tiny_data(n=8, seed=22)
        first = tools.local_opt(initial, train, epochs=1, batch_size=4, learning_rate=0.05, seed=23)
        second = tools.local_opt(initial, train, epochs=1, batch_size=4, learning_rate=0.05, seed=23)
        torch.testing.assert_close(initial, original, rtol=0, atol=0)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        self.assertEqual(first.shape, initial.shape)
        self.assertTrue(torch.isfinite(first).all())
        self.assertFalse(torch.equal(first, initial))

    def test_initialization_calls_local_opt_once_per_client_from_common_base(self):
        clients = [{"train": tiny_data(seed=i)} for i in range(3)]
        starts = []

        def fake_local_opt(weights, train, *args, **kwargs):
            starts.append(weights.clone())
            return weights.clone() + 0.001 * len(starts)

        with patch("tools.local_opt", side_effect=fake_local_opt) as optimize:
            models = tools.initialize_models(clients, epochs=2, batch_size=4, learning_rate=0.05, seed=31)
        self.assertEqual(optimize.call_count, len(clients))
        self.assertEqual(len(models), len(clients))
        for start in starts[1:]:
            torch.testing.assert_close(start, starts[0], rtol=0, atol=0)
        self.assertFalse(torch.equal(models[0], models[1]))

    def test_local_mnist_splits_are_disjoint_deterministic_and_only_3_or_8(self):
        data_dir = PROJECT_DIR / "data"
        raw_file = data_dir / "MNIST" / "raw" / "train-labels-idx1-ubyte"
        if not raw_file.is_file():
            self.skipTest("Place the local MNIST raw files in data/MNIST/raw first")
        raw_labels = np.frombuffer(raw_file.read_bytes(), dtype=np.uint8, offset=8)
        filtered_labels = (raw_labels[np.isin(raw_labels, [3, 8])] == 8).astype(int)
        first = tools.make_clients(data_dir, n_clients=3, n_train=8, n_validation=4, seed=41)
        second = tools.make_clients(data_dir, n_clients=3, n_train=8, n_validation=4, seed=41)
        used_indices = set()
        for a, b in zip(first, second):
            for split, key in (("train", "train_indices"), ("validation", "validation_indices")):
                indices = np.asarray(a[key], dtype=int)
                self.assertEqual(len(indices), 8 if split == "train" else 4)
                self.assertTrue(used_indices.isdisjoint(indices.tolist()))
                used_indices.update(indices.tolist())
                np.testing.assert_array_equal(indices, b[key])
                self.assertTrue(((indices >= 0) & (indices < len(filtered_labels))).all())
                images, labels = a[split]
                self.assertEqual(tuple(images.shape), (len(indices), 1, 28, 28))
                np.testing.assert_array_equal(labels.numpy(), filtered_labels[indices])
                torch.testing.assert_close(images, b[split][0], rtol=0, atol=0)

    def test_bggc_matches_ggc_and_respects_batch_bound_without_mutation(self):
        models = [tools.new_weights(seed=50 + i) for i in range(5)]
        originals = [weights.clone() for weights in models]
        validation_reward = tools.make_reward(tiny_data(n=6, seed=56))
        selected, violations = ggc(models, 0, validation_reward, budget=2, seed=57)
        batched = bggc(models, 0, validation_reward, budget=2, seed=57)
        self.assertEqual(batched["selected"], selected)
        self.assertEqual(batched["violations"], violations)
        self.assertLessEqual(batched["max_batch"], 2)
        self.assertEqual(batched["batches_first_pass"], 2)
        self.assertGreaterEqual(batched["batches_second_pass"], 1)
        self.assertLessEqual(batched["batches_second_pass"], 2)
        for before, after in zip(originals, models):
            torch.testing.assert_close(after, before, rtol=0, atol=0)

    def test_exact_opt_enumerates_the_same_candidate_pool_including_empty(self):
        models = [tools.new_weights(seed=60 + i) for i in range(4)]
        validation = tiny_data(n=5, seed=65)
        candidates = frozenset({1, 3})
        best, value, rewards = exact_opt(models, 0, tools.make_reward(validation), candidates)
        expected = {}
        for size in range(len(candidates) + 1):
            for subset in combinations(sorted(candidates), size):
                peers = frozenset(subset)
                expected[peers] = independent_reward(independent_average(models, 0, peers), validation)
        self.assertEqual(set(rewards), set(expected))
        self.assertIn(frozenset(), rewards)
        for peers in expected:
            self.assertAlmostEqual(rewards[peers], expected[peers], places=12)
        self.assertAlmostEqual(value, max(expected.values()), places=12)
        self.assertEqual(value, rewards[best])
        self.assertTrue(best.issubset(candidates))

    def test_exact_opt_caps_only_the_optimum_and_keeps_all_cached_subsets(self):
        # A small numeric utility isolates cardinality bookkeeping from CNN inference.
        models = [torch.tensor(values) for values in
                  ([0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [4.0, 4.0])]
        candidates = frozenset({1, 2, 3})
        center = torch.tensor([1.5, 1.5])

        def score(weights):
            return -float(torch.linalg.vector_norm(weights - center))

        expected = {}
        for size in range(4):
            for subset in combinations(sorted(candidates), size):
                peers = frozenset(subset)
                expected[peers] = score(independent_average(models, 0, peers))
        for budget in (0, 1, len(candidates), None):
            with self.subTest(budget=budget):
                best, value, rewards = exact_opt(models, 0, score, candidates, budget=budget)
                cap = len(candidates) if budget is None else budget
                self.assertLessEqual(len(best), cap)
                self.assertAlmostEqual(value, max(v for s, v in expected.items() if len(s) <= cap))
                self.assertEqual(set(rewards), set(expected))
                self.assertEqual(len(rewards), 2 ** len(candidates))
                self.assertIn(candidates, rewards)  # GGC still queries its full upper set.
                for peers, direct_value in expected.items():
                    self.assertAlmostEqual(rewards[peers], direct_value)

    def test_frozen_experiment_calls_no_local_opt_and_preserves_models(self):
        models = [tools.new_weights(seed=70 + i) for i in range(3)]
        originals = [weights.clone() for weights in models]
        validation = tiny_data(n=6, seed=74)
        with patch("experiments.local_opt", side_effect=AssertionError("Unexpected LocalOpt call")):
            first = frozen_experiment(models, validation, calls=12, seed=75)
            second = frozen_experiment(models, validation, calls=12, seed=75)
        np.testing.assert_array_equal(first["rewards"], second["rewards"])
        np.testing.assert_array_equal(first["violations"], second["violations"])
        np.testing.assert_allclose(first["average_rewards"], np.cumsum(first["rewards"]) / np.arange(1, 13))
        self.assertTrue(np.all(first["rewards"] <= first["opt_reward"] + 1e-12))
        for before, after in zip(originals, models):
            torch.testing.assert_close(after, before, rtol=0, atol=0)

    def test_one_dpfl_round_uses_one_shared_local_snapshot(self):
        clients = [{"train": tiny_data(n=8, seed=80 + i),
                    "validation": tiny_data(n=4, seed=90 + i)} for i in range(3)]
        initial = [tools.new_weights(seed=100).clone() for _ in clients]
        originals = [weights.clone() for weights in initial]
        neighborhoods = [frozenset(j for j in range(3) if j != k) for k in range(3)]
        seed = 101
        local_snapshot = [
            tools.local_opt(initial[k], client["train"], epochs=1, batch_size=4,
                            learning_rate=0.05, seed=seed + 1000 + k)
            for k, client in enumerate(clients)
        ]
        rng = np.random.default_rng(seed)
        expected_next = []
        for k, client in enumerate(clients):
            selection_seed = int(rng.integers(0, 2**31 - 1))
            selected, _ = ggc(local_snapshot, k, tools.make_reward(client["validation"]),
                              candidates=neighborhoods[k], seed=selection_seed)
            expected_next.append(independent_average(local_snapshot, k, selected))
        result = dpfl_experiment(clients, initial, neighborhoods, rounds=1, local_epochs=1,
                                 batch_size=4, learning_rate=0.05, seed=seed, target=0)
        for k in range(3):
            torch.testing.assert_close(initial[k], originals[k], rtol=0, atol=0)
            torch.testing.assert_close(result["local_history"][0][k], local_snapshot[k], rtol=0, atol=0)
            torch.testing.assert_close(result["models"][k], expected_next[k], rtol=0, atol=0)
            torch.testing.assert_close(result["model_history"][1][k], expected_next[k], rtol=0, atol=0)
        self.assertAlmostEqual(result["rewards"][0], independent_reward(expected_next[0], clients[0]["validation"]))
        values = [independent_reward(independent_average(local_snapshot, 0, subset), clients[0]["validation"])
                  for size in range(3) for subset in combinations([1, 2], size)]
        self.assertAlmostEqual(result["opt_rewards"][0], max(values))


if __name__ == "__main__":
    unittest.main()
