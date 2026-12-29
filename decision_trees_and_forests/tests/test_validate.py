"""Engine check for control validation (T-ENG-12)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from engine.validate import check_controls  # noqa: E402


class TestValidate(unittest.TestCase):
    """AC1, AC2, AC4, AC5: readable errors for out-of-range controls."""

    def test_tc_eng_12_out_of_range_raise_and_defaults_pass(self):
        """Each bad control raises ValueError; valid defaults return None."""
        self.assertIsNone(check_controls(100, 0.15, 4, 50, 0))
        with self.assertRaises(ValueError):
            check_controls(10, 0.15, 4, 50, 0)
        with self.assertRaises(ValueError):
            check_controls(100, 0.5, 4, 50, 0)
        with self.assertRaises(ValueError):
            check_controls(100, 0.15, 25, 50, 0)
        with self.assertRaises(ValueError):
            check_controls(100, 0.15, 4, 300, 0)
        with self.assertRaises(ValueError):
            check_controls(100, 0.15, 4, 10, 10)


if __name__ == "__main__":
    unittest.main()
