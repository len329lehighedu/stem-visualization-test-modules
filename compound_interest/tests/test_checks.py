"""Input validation tests."""
import unittest

from engine import checks


class TestChecks(unittest.TestCase):
    def test_tc_eng_12_invalid_inputs(self):
        """AC10: negative, text, NaN, inf and years out of range raise ValueError."""
        bad = [
            dict(deposit=-1),
            dict(annual_rate=-2),
            dict(deposit="abc"),
            dict(deposit=float("nan")),
            dict(deposit=float("inf")),
            dict(years=0),
            dict(years=51),
            dict(years=2.5),
        ]
        for kw in bad:
            with self.subTest(kw=kw):
                with self.assertRaises(ValueError) as ctx:
                    checks.validate_inputs(**kw)
                self.assertTrue(str(ctx.exception))

    def test_valid_inputs_pass(self):
        """AC10: valid inputs do not raise."""
        checks.validate_inputs(deposit=1000, annual_rate=5, years=10, monthly_deposit=100, inflation_rate=4)


if __name__ == "__main__":
    unittest.main()
