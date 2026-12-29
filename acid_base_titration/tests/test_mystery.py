"""Mystery oracle: 20 seeds within 1%, same seed reproduces, truth hidden before submit."""
import unittest

import numpy as np

from engine import mystery


class TestMystery(unittest.TestCase):
    def test_tc_ora_myst_twenty_seeds(self):
        """AC8: at least 19 of 20 seeds recover concentration within 1%."""
        good = 0
        for seed in range(20):
            run = mystery.new_run(seed)
            _, est = mystery.estimate_veq(run["run_id"])
            truth = mystery.true_concentration(run["run_id"])
            if abs(est - truth) / truth <= 0.01:
                good += 1
        self.assertGreaterEqual(good, 19)

    def test_tc_ora_edge_myst_dilute_hardest_seed(self):
        """AC8: dilute 0.01 M case checked explicitly with noise sd 0.02."""
        run = mystery.new_run(3, concentration=0.01)
        _, est = mystery.estimate_veq(run["run_id"])
        self.assertLessEqual(abs(est - 0.01) / 0.01, 0.01)

    def test_tc_eng_det_same_seed_reproduces(self):
        """AC8: same seed reproduces identical mystery concentration and readings."""
        a = mystery.new_run(7)
        truth_a = mystery.true_concentration(a["run_id"])
        b = mystery.new_run(7)
        self.assertEqual(truth_a, mystery.true_concentration(b["run_id"]))
        self.assertTrue(np.array_equal(a["pH"], b["pH"]))

    def test_truth_hidden_before_submit(self):
        """AC8: the hidden concentration is absent from the client payload before submit."""
        run = mystery.new_run(11)
        client = mystery.client_payload(run["run_id"])
        truth = mystery.true_concentration(run["run_id"])
        self.assertNotIn("true_concentration", client)
        self.assertNotIn(str(truth), repr(client))


if __name__ == "__main__":
    unittest.main()
