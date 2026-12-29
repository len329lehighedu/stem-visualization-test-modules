"""Tests for prediction outcome labels and the growing-loss rule."""
import unittest

from engine.descent import run_descent
from engine.prediction import compare_outcome, OUTCOMES
from tabs.bowl_tab import BOWL_OPTIONS
from tabs.landscapes_tab import OUTCOME_OPTIONS


class TestPrediction(unittest.TestCase):
    def test_tc_eng_14_outcome_labels(self):
        """AC8: converges for stable bowl, diverges for lr=1.1, stalls for plateau, crawls for lr=0.001."""
        t, f = run_descent("bowl", 3.0, 0.5, 0.0)
        self.assertEqual(compare_outcome(t, f), "converges")
        t, f = run_descent("bowl", 3.0, 1.1, 0.0)
        self.assertEqual(compare_outcome(t, f), "diverges")
        t, f = run_descent("plateau", 4.0, 0.5, 0.0)
        self.assertEqual(compare_outcome(t, f), "stalls")
        t, f = run_descent("bowl", 3.0, 0.001, 0.0)
        self.assertEqual(compare_outcome(t, f), "crawls")

    def test_tc_eng_15_growing_loss_is_divergence(self):
        """AC2: lr=1.01 on the bowl grows without reaching 1e6 and is labelled diverges, not crawls."""
        t, f = run_descent("bowl", 3.0, 1.01, 0.0)
        self.assertGreater(t["loss"][-1], t["loss"][0])
        self.assertEqual(compare_outcome(t, f), "diverges")

    def test_tc_eng_16_options_match_labels(self):
        """AC8: every prediction option on the run tabs is a label compare_outcome can return."""
        for option in BOWL_OPTIONS + OUTCOME_OPTIONS:
            self.assertIn(option, OUTCOMES)


if __name__ == "__main__":
    unittest.main()
