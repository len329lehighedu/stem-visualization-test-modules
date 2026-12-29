"""Input validation: readable ValueError for invalid N and zoom."""
import unittest

from engine.check_input import validate_n, validate_zoom


class TestInputValidation(unittest.TestCase):
    """AC10: invalid N and zoom raise readable messages."""

    def test_tc_eng_09_validate_n_rejects_bad_input(self):
        """AC10: 0, 1.5, 'abc', NaN, 1001 and -3 raise ValueError; 1 and 1000 accepted."""
        for bad in (0, 1.5, "abc", float("nan"), 1001, -3):
            with self.assertRaises(ValueError) as ctx:
                validate_n(bad)
            self.assertIn("N", str(ctx.exception))
        self.assertEqual(validate_n(1), 1)
        self.assertEqual(validate_n(1000), 1000)

    def test_tc_eng_10_validate_zoom_bounds(self):
        """AC10: zoom accepts 0.05 and 1.0; rejects 0.02, 0, 1.5 and NaN."""
        self.assertEqual(validate_zoom(0.05), 0.05)
        self.assertEqual(validate_zoom(1.0), 1.0)
        for bad in (0.02, 0, 1.5, float("nan")):
            with self.assertRaises(ValueError):
                validate_zoom(bad)


if __name__ == "__main__":
    unittest.main()
