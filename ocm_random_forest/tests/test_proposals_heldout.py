"""AC6 / F5: each proposal is matched to the nearest held-out real experiment and its real yield is shown."""
import unittest

import numpy as np
import pandas as pd

from engine import proposals as pr
from tests.test_proposals import INPUTS, fit, synthetic


class TestHeldOutMatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = synthetic()
        cls.model, cls.imp = fit(cls.df)
        cls.train = cls.df.iloc[:400].reset_index(drop=True)
        cls.test = cls.df.iloc[400:].reset_index(drop=True)
        train_a = cls.train[cls.train["Name"] == "A"].reset_index(drop=True)
        cls.info = pr.build_candidates(train_a, "A", 0, INPUTS)
        cls.scored = pr.score_candidates(cls.model, cls.imp, cls.info["candidates"])

    def test_t_heldout_matches_each_proposal(self):
        """AC6: five proposals each get one matched held-out row of catalyst A with its real yield."""
        res = pr.rank_proposals(self.scored, 0.5, self.info)
        matched = pr.match_held_out(res["blended"]["entries"], self.model, self.imp, self.test,
                                    self.info["varied"], self.info["ranges"], INPUTS, "A")
        self.assertEqual(len(matched), 5)
        a_test = self.test[self.test["Name"] == "A"]
        real = set(np.round(a_test["C2y"].to_numpy(float), 6))
        for m in matched:
            self.assertIn(round(m["real_yield"], 6), real)
            self.assertTrue(np.isfinite(m["abs_error"]))
            self.assertGreaterEqual(m["abs_error"], 0.0)

    def test_t_heldout_empty_for_absent_catalyst(self):
        """AC6,AC7: no held-out rows of the catalyst gives an empty match list."""
        res = pr.rank_proposals(self.scored, 0.5, self.info)
        matched = pr.match_held_out(res["blended"]["entries"], self.model, self.imp,
                                    self.test.iloc[:0], self.info["varied"], self.info["ranges"],
                                    INPUTS, "A")
        self.assertEqual(matched, [])


if __name__ == "__main__":
    unittest.main()
