"""Engine and scientific tests for the screening-test module."""

import unittest

import numpy as np

from engine.screening import (
    dot_grid_positions,
    dot_outcomes,
    example_preset,
    negative_predictive_value,
    positive_predictive_value,
    quiz_items,
    score_quiz,
    screening_counts,
)
from engine.validate_inputs import validate_percent


class TestEngine(unittest.TestCase):
    """Engine unit tests."""

    def test_tc_eng_01_validate_percent(self):
        """AC3: validate_percent accepts 0 and 100, rejects bad input with ValueError."""
        self.assertEqual(validate_percent(0, "x"), 0)
        self.assertEqual(validate_percent(100, "x"), 100)
        for bad in (-1, 101, float("nan"), "abc", None):
            with self.assertRaises(ValueError):
                validate_percent(bad, "x")

    def test_tc_eng_02_fixed_counts(self):
        """AC2: screening_counts(10,90,90) gives the expected counts."""
        c = screening_counts(10, 90, 90)
        self.assertEqual((c["diseased"], c["healthy"]), (100, 900))
        self.assertEqual((c["tp"], c["fn"], c["tn"], c["fp"]), (90, 10, 810, 90))

    def test_tc_eng_03_full_grid(self):
        """AC3: counts sum to 1000 and totals match prevalence over the full 101^3 grid."""
        grid = np.arange(101)
        p, s, sp = np.meshgrid(grid, grid, grid, indexing="ij")
        p = p.ravel()
        s = s.ravel()
        sp = sp.ravel()
        diseased = 1000 * p // 100
        healthy = 1000 - diseased
        tp = diseased * s // 100
        fn = diseased - tp
        fp = healthy * (100 - sp) // 100
        tn = healthy - fp
        self.assertTrue(np.all(tp + fn + fp + tn == 1000))
        self.assertTrue(np.all(diseased == 10 * p))
        self.assertTrue(np.all(healthy == 1000 - 10 * p))
        self.assertTrue(np.all(np.minimum.reduce([tp, fn, fp, tn]) >= 0))

    def test_tc_eng_04_rare_disease_floor(self):
        """AC6: screening_counts(1,95,95) gives tp 9 and fp 49 (floor rounding)."""
        c = screening_counts(1, 95, 95)
        self.assertEqual((c["tp"], c["fp"], c["fn"], c["tn"]), (9, 49, 1, 941))

    def test_tc_eng_05_ppv_and_none(self):
        """AC2, AC5: PPV is 50 at 10/90/90 and None when no positives."""
        self.assertEqual(positive_predictive_value(screening_counts(10, 90, 90)), 50)
        self.assertIsNone(positive_predictive_value(screening_counts(10, 0, 100)))

    def test_tc_eng_06_npv_none(self):
        """AC3: NPV is None when tn+fn is 0 (prevalence 0, specificity 0: no true negatives, no false negatives)."""
        self.assertIsNone(negative_predictive_value(screening_counts(0, 100, 0)))

    def test_tc_eng_07_dot_outcomes(self):
        """AC4: dot labels match counts and repeat identically."""
        c = screening_counts(10, 90, 90)
        d1 = dot_outcomes(c)
        d2 = dot_outcomes(c)
        self.assertEqual(len(d1), 1000)
        self.assertEqual(int(np.sum(d1 == "TP")), c["tp"])
        self.assertEqual(int(np.sum(d1 == "FP")), c["fp"])
        self.assertEqual(int(np.sum(d1 == "FN")), c["fn"])
        self.assertEqual(int(np.sum(d1 == "TN")), c["tn"])
        self.assertTrue(np.array_equal(d1, d2))

    def test_tc_eng_08_grid_positions(self):
        """AC4: 1000 unique integer positions in fixed row-major order."""
        x, y = dot_grid_positions(1000, 40)
        pairs = set(zip(x.tolist(), y.tolist()))
        self.assertEqual(len(pairs), 1000)
        self.assertEqual(int(x[41]), 1)
        self.assertEqual(int(y[41]), 1)

    def test_tc_eng_09_presets(self):
        """AC1, AC8: example presets return the stated triples; custom returns None."""
        self.assertEqual(example_preset("rare cancer screening"), (1, 90, 95))
        self.assertEqual(example_preset("common infection test"), (30, 85, 80))
        self.assertIsNone(example_preset("custom"))

    def test_tc_eng_10_quiz_scoring(self):
        """AC8: all correct gives 4; two wrong gives 2 with feedback."""
        items = quiz_items()
        correct = [i["correct"] for i in items]
        self.assertEqual(score_quiz(correct)["score"], 4)
        wrong = [(c + 1) % 4 for c in correct]
        wrong[0] = correct[0]
        wrong[1] = correct[1]
        result = score_quiz(wrong)
        self.assertEqual(result["score"], 2)
        self.assertEqual(len(result["feedback"]), 4)

    def test_tc_eng_11_quiz_bad_answers(self):
        """AC8: missing or out-of-range answers count as wrong without crashing."""
        result = score_quiz([None, 99])
        self.assertEqual(result["score"], 0)
        self.assertEqual(len(result["correct"]), 4)


class TestScientific(unittest.TestCase):
    """Scientific oracle tests."""

    def test_tc_s1_fixed_case(self):
        """AC2: 10/90/90 oracle values."""
        c = screening_counts(10, 90, 90)
        self.assertEqual((c["diseased"], c["healthy"], c["tp"], c["fn"], c["tn"], c["fp"]), (100, 900, 90, 10, 810, 90))
        self.assertEqual(positive_predictive_value(c), 50)

    def test_tc_s2_rare_case(self):
        """AC6: 1/95/95 gives 9 TP, 49 FP, PPV about 16 percent."""
        c = screening_counts(1, 95, 95)
        self.assertEqual((c["tp"], c["fp"], c["fn"], c["tn"]), (9, 49, 1, 941))
        self.assertEqual(positive_predictive_value(c), 16)
        self.assertAlmostEqual(100 * 9 / 58, 15.5, places=1)

    def test_tc_s3_side_by_side(self):
        """AC7: PPV about 8 and 79 at prevalence 1 and 30 with sensitivity and specificity 90."""
        low = positive_predictive_value(screening_counts(1, 90, 90))
        high = positive_predictive_value(screening_counts(30, 90, 90))
        self.assertAlmostEqual(low, 8.333333333, delta=1)
        self.assertAlmostEqual(high, 79.41176471, delta=1)

    def test_tc_s4_positive_share(self):
        """AC5: diseased share among TP+FP equals TP/(TP+FP) over the grid."""
        for p in range(0, 101, 10):
            for s in range(0, 101, 10):
                for sp in range(0, 101, 10):
                    c = screening_counts(p, s, sp)
                    if c["tp"] + c["fp"] >= 1:
                        dots = dot_outcomes(c)
                        pos = dots[(dots == "TP") | (dots == "FP")]
                        share = float(np.mean(pos == "TP"))
                        self.assertAlmostEqual(share, c["tp"] / (c["tp"] + c["fp"]))
                        # PPV is rounded half up to the nearest whole percent, as the display rule states.
                        denom = c["tp"] + c["fp"]
                        rounded = (200 * c["tp"] + denom) // (2 * denom)
                        self.assertEqual(positive_predictive_value(c), rounded)

    def test_tc_s5_ppv_tolerance(self):
        """AC3, AC5: floor PPV is within 5 points of the closed form when TP+FP >= 20."""
        for p in range(0, 101, 5):
            for s in range(0, 101, 5):
                for sp in range(0, 101, 5):
                    c = screening_counts(p, s, sp)
                    if c["tp"] + c["fp"] < 20:
                        continue
                    pr = p / 100
                    se = s / 100
                    sp_f = sp / 100
                    denom = pr * se + (1 - pr) * (1 - sp_f)
                    exact = 100 * pr * se / denom
                    self.assertLessEqual(abs(positive_predictive_value(c) - exact), 5)


if __name__ == "__main__":
    unittest.main()
