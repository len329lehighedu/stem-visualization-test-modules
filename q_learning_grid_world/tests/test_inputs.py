"""Tests for settings validation and extreme slider values."""
import unittest

from engine import check_input, grid, qlearn

BASE = dict(alpha=0.5, gamma=0.95, epsilon=0.2, step_cost=0.04, n_episodes=50)


def _with(**kw):
    d = dict(BASE)
    d.update(kw)
    return d


class TestInputs(unittest.TestCase):
    def test_t_in_01_invalid_rejected(self):
        """AC9: out-of-range settings raise ValueError with a readable message."""
        bad = [_with(alpha=1.5), _with(alpha=-0.1), _with(gamma=1.2), _with(epsilon=-0.1),
               _with(epsilon=1.5), _with(step_cost=-0.01), _with(step_cost=0.2),
               _with(n_episodes=10), _with(n_episodes=5000)]
        for s in bad:
            with self.assertRaises(ValueError):
                check_input.validate_settings(s["alpha"], s["gamma"], s["epsilon"], s["step_cost"], s["n_episodes"])

    def test_t_in_02_extremes_accepted(self):
        """AC5: minimum and maximum slider values are accepted."""
        for alpha, gamma, eps, sc, n in [(0.05, 0, 0, 0, 50), (1.0, 0.99, 1, 0.1, 2000)]:
            check_input.validate_settings(alpha, gamma, eps, sc, n)

    def test_t_in_03_eps_extremes_finite(self):
        """AC5: epsilon 0 and 1 train without error and give finite Q."""
        import numpy as np
        layout = grid.preset("open_room")
        for eps in (0.0, 1.0):
            res = qlearn.train(layout, _with(epsilon=eps), seed=0)
            self.assertTrue(np.all(np.isfinite(res.Q)))


if __name__ == "__main__":
    unittest.main()
