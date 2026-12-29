"""AC4, AC6, AC7, AC8 checks on error curves, best k and invalid input."""
import unittest

import numpy as np

from engine.model import Engine


class TestKnnErrors(unittest.TestCase):
    """Error-curve oracle and validation checks."""

    def setUp(self):
        self.engine = Engine()

    def test_tc_04_k1_training_error_zero(self):
        """TC04 AC4: k=1 training error is exactly 0; curve lengths equal k_max."""
        for layout in ("blobs", "moons"):
            for seed_counter in range(3):
                for noise in (0.0, 0.1, 0.4):
                    run = self.engine.build_run(layout, 100, noise, seed_counter)
                    self.assertEqual(len(run["train_error"]), run["k_max"])
                    self.assertEqual(len(run["test_error"]), run["k_max"])
                    self.assertEqual(float(run["train_error"][0]), 0.0)
                    rows = dict(self.engine.accuracy_table(run, 1))
                    self.assertEqual(rows["training errors (count)"], 0)

    def test_tc_05_label_noise_raises_k1_test_error(self):
        """TC05 AC6: moons, n=100, 20 seeds: gap at least 0.05 and in 80% of seeds."""
        gaps = []
        for seed in range(20):
            clean = self.engine.build_run("moons", 100, 0.0, seed)
            noisy = self.engine.build_run("moons", 100, 0.2, seed)
            self.assertEqual(float(noisy["train_error"][0]), 0.0)
            gaps.append(float(noisy["test_error"][0] - clean["test_error"][0]))
        gaps = np.array(gaps)
        self.assertGreaterEqual(float(gaps.mean()), 0.05)
        self.assertGreaterEqual(float(np.mean(gaps > 0)), 0.8)

    def test_tc_06_blobs_error_floor(self):
        """TC06 AC4: blobs best test error averages at least 0.10 over seeds 0-4."""
        best = []
        for seed in range(5):
            run = self.engine.build_run("blobs", 100, 0.0, seed)
            best.append(float(np.min(run["test_error"])))
        self.assertGreaterEqual(float(np.mean(best)), 0.10)

    def test_tc_13_best_k_smallest_on_ties(self):
        """TC13 AC7: best k is argmin with smallest-k tie-break; changes with seed."""
        run = self.engine.build_run("moons", 100, 0.1, 0)
        expected = int(np.flatnonzero(run["test_error"] == run["test_error"].min())[0]) + 1
        self.assertEqual(self.engine.best_k(run), expected)
        self.assertEqual(run["best_k"], expected)
        bks = {self.engine.build_run("moons", 100, 0.1, c)["best_k"] for c in range(6)}
        self.assertGreater(len(bks), 1)

    def test_tc_14_invalid_inputs_return_messages(self):
        """TC14 AC8: invalid inputs raise ValueError with a readable message only."""
        bad_runs = [
            ("moons", 0, 0.1, 0),
            ("moons", -5, 0.1, 0),
            ("moons", 100, 0.9, 0),
            ("circles", 100, 0.1, 0),
        ]
        for layout, n, noise, c in bad_runs:
            with self.assertRaises(ValueError) as ctx:
                self.engine.build_run(layout, n, noise, c)
            self.assertTrue(str(ctx.exception))
        run = self.engine.build_run("moons", 100, 0.1, 0)
        for k in (0, 100):
            with self.assertRaises(ValueError) as ctx:
                self.engine.validate_k(k, run["n_train"])
            self.assertTrue(str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
