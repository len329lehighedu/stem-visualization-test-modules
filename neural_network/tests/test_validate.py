"""AC11: out-of-range values raise readable errors."""
import unittest

from engine.validate import check_controls
from engine import data


class TestValidate(unittest.TestCase):
    def test_tc_u13_n_hidden_out_of_range(self):
        """AC11: n_hidden 0 and 31 are rejected with a readable message."""
        for bad in (0, 31):
            with self.assertRaises(ValueError) as ctx:
                check_controls(n_hidden=bad)
            self.assertIn("Hidden neurons", str(ctx.exception).replace("N hidden", "Hidden").replace("n hidden", "Hidden") or "between")

    def test_tc_u14_noise_and_points_out_of_range(self):
        """AC11: noise above 0.6 and n_points below 40 raise a readable error."""
        with self.assertRaises(ValueError):
            check_controls(noise_sd=0.7)
        with self.assertRaises(ValueError):
            data.make_dataset("moons", 0.1, 39, 0.5)


if __name__ == "__main__":
    unittest.main()
