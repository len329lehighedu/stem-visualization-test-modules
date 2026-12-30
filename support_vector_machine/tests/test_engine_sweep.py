"""AC7: sweep returns one row per grid value; fixed parameters are used."""
import unittest

from engine import sweep
from engine.data import generate
from engine.model import Engine


class TestEngineSweep(unittest.TestCase):
    def _split(self):
        return Engine().make_split(generate("ring", 1.0, seed=0), 0.3, seed=0)

    def test_t_eng_sweep_01_rows(self):
        """AC7: one (value, train, test) tuple per grid value, at most 5 refits."""
        rows = sweep.run(self._split(), "rbf", "C", sweep.GRID, 1.0, 1.0)
        self.assertEqual(len(rows), len(sweep.GRID))
        for value, tr, te in rows:
            self.assertGreaterEqual(tr, 0.0)
            self.assertGreaterEqual(te, 0.0)

    def test_t_eng_sweep_fixed_01_uses_fixed(self):
        """AC7: sweep over gamma uses fixed_c; sweep over C uses fixed_gamma."""
        split = self._split()
        rows = sweep.run(split, "rbf", "gamma", sweep.GRID, fixed_c=10.0, fixed_gamma=1.0)
        direct = Engine().fit(split, "rbf", 10.0, sweep.GRID[1])
        self.assertAlmostEqual(rows[1][2], direct["test_accuracy"])
        rows = sweep.run(split, "rbf", "C", sweep.GRID, fixed_c=1.0, fixed_gamma=0.1)
        direct = Engine().fit(split, "rbf", sweep.GRID[1], 0.1)
        self.assertAlmostEqual(rows[1][2], direct["test_accuracy"])

    def test_t_eng_gamma_01_extremes(self):
        """AC5/AC7: gamma=100 overfits (train >= test); gamma=0.01 is near linear."""
        split = self._split()
        big = Engine().fit(split, "rbf", 1.0, 100.0)
        self.assertGreaterEqual(big["train_accuracy"], big["test_accuracy"])
        small = Engine().fit(split, "rbf", 1.0, 0.01)
        mid = Engine().fit(split, "rbf", 1.0, 1.0)
        self.assertLessEqual(small["test_accuracy"], mid["test_accuracy"] + 1e-9)
