"""Input validation tests: accepted lists, rejected text, value limits, presets."""

import unittest

from engine.inputs import parse_list, make_preset
from engine.traces import trace_bubble, trace_quicksort


class TestInputs(unittest.TestCase):
    def test_tc_eng_08_parse_accepts_mixed_separators(self):
        """AC1: commas or whitespace, leading minus, duplicates and negatives."""
        self.assertEqual(parse_list("5, 2, 9, 1, 7, 3"), [5, 2, 9, 1, 7, 3])
        self.assertEqual(parse_list("3 -1  3\t2"), [3, -1, 3, 2])

    def test_tc_eng_09_parse_rejects_bad_input(self):
        """AC1: empty, letters, decimals, nan, inf and 13 values raise ValueError with a message."""
        for bad in ("", "   ", "a", "1.5", "nan", "inf", "1 2 3 4 5 6 7 8 9 10 11 12 13"):
            with self.assertRaises(ValueError) as ctx:
                parse_list(bad)
            self.assertTrue(str(ctx.exception))

    def test_tc_eng_10_parse_rejects_large_values(self):
        """AC1: values with absolute value above 1,000,000 are rejected."""
        with self.assertRaises(ValueError):
            parse_list("1000001, 2")
        with self.assertRaises(ValueError):
            parse_list("-1000001")
        self.assertEqual(parse_list("1000000, -1000000"), [1000000, -1000000])

    def test_tc_eng_11_presets(self):
        """AC7: presets give 8 to 12 integers; many-duplicates uses at most 3 values; same seed reproduces."""
        for name in ("random", "already sorted", "reversed", "many duplicates"):
            values = make_preset(name, 10, 42)
            self.assertTrue(8 <= len(values) <= 12)
            self.assertEqual(values, make_preset(name, 10, 42))
        dup = make_preset("many duplicates", 12, 42)
        self.assertLessEqual(len(set(dup)), 3)

    def test_tc_eng_13_both_sorts_on_same_parsed_list(self):
        """AC1, AC2: both sorts run on the same parsed list without mutating it."""
        values = parse_list("4, -2, 4")
        trace_bubble(values)
        trace_quicksort(values)
        self.assertEqual(values, [4, -2, 4])


if __name__ == "__main__":
    unittest.main()
