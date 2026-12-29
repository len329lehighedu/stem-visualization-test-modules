"""Mystery dataset tests."""
import unittest

import numpy as np

from engine.mystery import make_mystery, displayed_fields, feedback, MAX_MYSTERY_NOISE
from engine.kinetics import identify_order


class TestMysteryEngine(unittest.TestCase):
    def test_tc_eng_09_noise_bound_and_determinism(self):
        """AC8: noise at most 0.03, deterministic per seed, order in {0,1,2} for seeds 1..50."""
        for seed in range(1, 51):
            d1 = make_mystery(seed)
            d2 = make_mystery(seed)
            self.assertLessEqual(d1["hidden"]["noise_sd"], MAX_MYSTERY_NOISE)
            self.assertIn(d1["hidden"]["order"], (0, 1, 2))
            np.testing.assert_array_equal(d1["A"], d2["A"])

    def test_tc_eng_09_noiseless_order_recovered(self):
        """AC8: identify_order on noiseless mystery sets recovers the hidden order."""
        from engine.kinetics import rate_curve, span_end
        for seed in range(1, 51):
            d = make_mystery(seed)
            h = d["hidden"]
            t, a = rate_curve(h["order"], h["a0"], h["k"], span_end(h["order"], h["a0"], h["k"]))
            self.assertEqual(identify_order(t, a)["best"], h["order"])

    def test_tc_ui_02_answer_hidden_before_reveal(self):
        """AC8: displayed fields do not contain the hidden order or k."""
        d = make_mystery(1)
        shown = displayed_fields(d)
        self.assertNotIn("hidden", shown)
        self.assertNotIn("order", shown)

    def test_tc_ui_02_feedback_matches_order(self):
        """AC8: feedback matches the stored order for seeds 1..50."""
        for seed in range(1, 51):
            d = make_mystery(seed)
            true = d["hidden"]["order"]
            self.assertIn("Correct", feedback(true, d))
            wrong = (true + 1) % 3
            self.assertIn("Not this time", feedback(wrong, d))


if __name__ == "__main__":
    unittest.main()
