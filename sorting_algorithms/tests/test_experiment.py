"""Size experiment tests: ratio ranges, bubble mean, reproducibility across seeds."""

import unittest

from engine.experiment import run_size_experiment


class TestExperiment(unittest.TestCase):
    def test_tc_eng_12_experiment_ranges(self):
        """AC6: seed 42, 10 trials: ratio at 10 in [1,3]; at 200 at least 6; bubble near n(n-1)/2; ratio grows."""
        result = run_size_experiment(trials=10, seed=42)
        ratio10, ratio200 = result["ratio"][0], result["ratio"][2]
        self.assertGreaterEqual(ratio10, 1.0)
        self.assertLessEqual(ratio10, 3.0)
        self.assertGreaterEqual(ratio200, 6.0)
        self.assertGreater(ratio200, ratio10)
        expected = 200 * 199 / 2
        self.assertLessEqual(abs(result["bubble_mean"][2] - expected) / expected, 0.15)

    def test_tc_eng_12_experiment_reproducible(self):
        """AC6: same seed reproduces identical numbers; checked over several seeds with a margin."""
        for seed in (42, 7, 123):
            a = run_size_experiment(trials=10, seed=seed)
            b = run_size_experiment(trials=10, seed=seed)
            self.assertEqual(a["bubble_mean"], b["bubble_mean"])
            self.assertEqual(a["quick_mean"], b["quick_mean"])

    def test_tc_eng_12_plot_sizes_pinned(self):
        """AC6: growth_curve at 200 is about 19900 and ratio_bar at 200 is at least 6."""
        result = run_size_experiment(trials=10, seed=42)
        self.assertEqual(result["n2_half"][2], 19900.0)
        self.assertGreaterEqual(result["ratio"][2], 6.0)


if __name__ == "__main__":
    unittest.main()
