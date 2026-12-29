"""Tests for validation, clipping and click rejection."""
import unittest

from engine.checks import validate_settings


class TestChecks(unittest.TestCase):
    def test_tc_eng_13_clipping_and_messages(self):
        """AC7: out-of-range lr, beta and start are clipped with a message; NaN and out-of-domain rejected."""
        s, msgs = validate_settings(2.0, 0.0, 1.0, "bowl")
        self.assertEqual(s["lr"], 1.5)
        self.assertTrue(any("clipped" in m for m in msgs))
        s, msgs = validate_settings(0.5, 0.0, (1.0, 1.0), "valley")
        self.assertEqual(s["lr"], 0.12)
        s, msgs = validate_settings(0.1, 1.5, 1.0, "bowl")
        self.assertEqual(s["beta"], 0.99)
        s, msgs = validate_settings(0.1, 0.0, float("nan"), "bowl")
        self.assertIsNone(s["start"])
        self.assertTrue(len(msgs) >= 1)
        s, msgs = validate_settings(0.1, 0.0, 6.0, "bowl")
        self.assertIsNone(s["start"])
        self.assertTrue(any("outside" in m for m in msgs))

    def test_tc_eng_11b_tiny_lr_no_crash(self):
        """AC3: lr=0.001 is accepted without messages."""
        s, msgs = validate_settings(0.001, 0.0, 3.0, "bowl")
        self.assertEqual(s["lr"], 0.001)
        self.assertEqual(msgs, [])


if __name__ == "__main__":
    unittest.main()
