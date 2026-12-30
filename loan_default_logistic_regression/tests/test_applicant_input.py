"""AC5 tests: applicant input validation and prediction."""
import unittest

from engine import Engine, applicant_input

ENGINE = Engine(42)


class TestApplicantInput(unittest.TestCase):
    def test_t_a01_valid_inputs_give_z(self):
        """AC5: T-A01 valid inputs return finite z and predict a probability."""
        z, err = ENGINE.parse_applicant("55", "0.35", "6")
        self.assertIsNone(err)
        self.assertEqual(len(z), 3)
        out = ENGINE.predict_applicant(z, ENGINE.fitted, 0.5)
        self.assertTrue(0 < out["probability"] < 1)
        self.assertIn(out["decision"], ("approve", "refuse"))

    def test_t_a02_invalid_inputs_rejected(self):
        """AC5: T-A02 NaN, text, out of range and infinite values give an error."""
        bad = [("nan", "0.3", "6"), ("abc", "0.3", "6"), ("55", "1.5", "6"),
               ("inf", "0.3", "6"), ("55", "0.3", "41")]
        for args in bad:
            z, err = ENGINE.parse_applicant(*args)
            self.assertIsNone(z)
            self.assertTrue(err)

    def test_t_a03_boundaries_accepted(self):
        """AC5: T-A03 boundary values are accepted."""
        for args in (("10", "0", "0"), ("200", "1", "40")):
            z, err = ENGINE.parse_applicant(*args)
            self.assertIsNone(err)


if __name__ == "__main__":
    unittest.main()
