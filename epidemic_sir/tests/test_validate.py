"""Input validation (AC4) and degenerate runs."""
import unittest

from engine.validate import validate_inputs
from engine.simulate import run_outbreak


class TestValidate(unittest.TestCase):
    def _args(self, **kw):
        base = dict(r0=2.5, infectious_days=5, vaccination_pct=0, isolation_pct=0,
                    isolation_delay_days=2, beds=60, town_type="simple")
        base.update(kw)
        return base

    def test_tc_eng_01_out_of_range_rejected(self):
        """AC4: out-of-range values raise ValueError."""
        bad = [dict(r0=0.4), dict(r0=6.5), dict(infectious_days=0), dict(infectious_days=22),
               dict(vaccination_pct=-1), dict(vaccination_pct=101), dict(isolation_pct=101),
               dict(isolation_delay_days=15), dict(beds=-1), dict(beds=301),
               dict(town_type="other"), dict(r0="abc")]
        for case in bad:
            with self.subTest(case=case):
                with self.assertRaises(ValueError):
                    validate_inputs(**self._args(**case))

    def test_tc_eng_02_boundary_accepted(self):
        """AC4: boundary values are accepted and normalised."""
        out = validate_inputs(**self._args(r0=0.5, infectious_days=1, vaccination_pct=0, beds=0))
        self.assertEqual(out["r0"], 0.5)
        out = validate_inputs(**self._args(r0=6, infectious_days=21, vaccination_pct=100, beds=300))
        self.assertEqual(out["beds"], 300)

    def test_tc_eng_10_zero_beds_and_isolation_run(self):
        """AC4: zero beds and zero isolation run without error."""
        tl = run_outbreak(dict(r0=2.5, infectious_days=5, vaccination_pct=0, isolation_pct=0,
                               isolation_delay_days=0, beds=0, town_type="simple", seed=3))
        self.assertEqual(int(tl["counts"]["beds_used"].max()), 0)

    def test_tc_eng_11_full_vaccination_no_infection(self):
        """AC4: vaccination at 100% gives zero new infections."""
        tl = run_outbreak(dict(r0=2.5, infectious_days=5, vaccination_pct=100, isolation_pct=0,
                               isolation_delay_days=0, beds=60, town_type="simple", seed=2))
        self.assertEqual(int(tl["counts"]["I"].max()), 0)


if __name__ == "__main__":
    unittest.main()
