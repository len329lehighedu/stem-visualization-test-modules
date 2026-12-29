"""Engine tests: oracle against SciPy, brightness, scaling, worked sum, steps."""

import unittest

import numpy as np
from scipy import ndimage, signal

from engine.check_input import parse_kernel
from engine.convolution import (correlate3x3, loop_reference, output_scaling,
                                worked_sum, step_mask, kernel_sum_note)
from engine.presets import PRESETS, starting_picture


def _binary(seed):
    rng = np.random.default_rng(seed)
    return (rng.random((16, 16)) < 0.5).astype(np.float64) * 255.0


class TestConvolution(unittest.TestCase):

    def test_tc_eng_01_scipy_oracle_zero_and_nearest(self):
        """AC8: correlate3x3 matches scipy for presets, seeds 0..19."""
        for seed in range(20):
            img = _binary(seed)
            for name, ker in PRESETS.items():
                ours = correlate3x3(img, ker, "zero")
                ref = ndimage.correlate(img, ker, mode="constant", cval=0.0)
                self.assertLessEqual(np.max(np.abs(ours - ref)), 1e-9, (seed, name))
                ours_c = correlate3x3(img, ker, "copy_edge")
                ref_c = ndimage.correlate(img, ker, mode="nearest")
                self.assertLessEqual(np.max(np.abs(ours_c - ref_c)), 1e-9, (seed, name))

    def test_tc_eng_02_skip_matches_valid_interior(self):
        """AC8: skip mode interior equals correlate2d valid; 60 NaN border cells."""
        for seed in range(20):
            img = _binary(seed)
            for name, ker in PRESETS.items():
                out = correlate3x3(img, ker, "skip")
                ref = signal.correlate2d(img, ker, mode="valid")
                self.assertLessEqual(np.max(np.abs(out[1:15, 1:15] - ref)), 1e-9)
                self.assertEqual(int(np.isnan(out).sum()), 60)
                self.assertEqual(int(np.isfinite(out).sum()), 196)

    def test_tc_eng_03_worked_sum_matches_output(self):
        """AC5: nine products sum to the raw output for random cells."""
        rng = np.random.default_rng(3)
        for seed in range(10):
            img = _binary(seed)
            ker = rng.uniform(-3, 3, size=(3, 3))
            for mode in ("zero", "copy_edge"):
                raw = correlate3x3(img, ker, mode)
                r, c = int(rng.integers(0, 16)), int(rng.integers(0, 16))
                patch, products, total = worked_sum(img, ker, mode, r, c)
                self.assertEqual(patch.shape, (3, 3))
                self.assertAlmostEqual(float(products.sum()), total, places=9)
                self.assertLessEqual(abs(total - raw[r, c]), 1e-9)

    def test_tc_eng_04_all_white_brightness(self):
        """AC7: blur keeps white interior; edge gives black interior."""
        img = np.full((16, 16), 255.0)
        for mode in ("zero", "copy_edge", "skip"):
            blur = correlate3x3(img, PRESETS["blur"], mode)
            interior = blur[1:15, 1:15]
            self.assertLessEqual(np.max(np.abs(interior - 255.0)), 1e-9)
            edge = correlate3x3(img, PRESETS["edge"], mode)
            self.assertLessEqual(np.max(np.abs(edge[1:15, 1:15])), 1e-9)

    def test_tc_eng_05_scaling_formulas(self):
        """AC9: clip equals np.clip; rescale maps min..max to 0..255."""
        raw = correlate3x3(_binary(1), PRESETS["edge"], "zero")
        clipped = output_scaling(raw, "clip")
        self.assertLessEqual(np.max(np.abs(clipped - np.clip(raw, 0, 255))), 1e-9)
        scaled = output_scaling(raw, "rescale")
        self.assertAlmostEqual(float(scaled.min()), 0.0, places=9)
        self.assertAlmostEqual(float(scaled.max()), 255.0, places=9)
        lo, hi = raw.min(), raw.max()
        expected = (raw - lo) / (hi - lo) * 255
        self.assertLessEqual(np.max(np.abs(scaled - expected)), 1e-9)

    def test_tc_eng_06_clip_and_rescale_differ(self):
        """AC9: sharpen and edge on a drawing differ between clip and rescale."""
        img = starting_picture()
        for name in ("sharpen", "edge"):
            raw = correlate3x3(img, PRESETS[name], "zero")
            diff = np.abs(output_scaling(raw, "clip") - output_scaling(raw, "rescale"))
            self.assertGreater(int(np.sum(diff > 1e-9)), 0)

    def test_tc_eng_07_identity_zero_and_repeat(self):
        """AC7/AC8: identity returns input; zero kernel gives black; repeats identical."""
        img = _binary(4)
        ident = np.zeros((3, 3))
        ident[1, 1] = 1.0
        self.assertTrue(np.array_equal(correlate3x3(img, ident, "zero"), img))
        zero_out = correlate3x3(img, np.zeros((3, 3)), "copy_edge")
        self.assertTrue(np.all(zero_out == 0.0))
        a = correlate3x3(img, PRESETS["sharpen"], "zero")
        b = correlate3x3(img, PRESETS["sharpen"], "zero")
        self.assertTrue(np.array_equal(a, b))

    def test_tc_eng_08_step_mask_raster(self):
        """AC6: step_mask fills the first k cells in raster order."""
        for k in (0, 1, 13, 255, 256):
            mask = step_mask(k)
            self.assertEqual(int(mask.sum()), k)
            self.assertTrue(np.all(mask.ravel()[:k]))
            self.assertFalse(np.any(mask.ravel()[k:]))

    def test_tc_eng_09_parse_kernel_errors(self):
        """AC3: good kernel parses; bad text raises ValueError."""
        k = parse_kernel("1,2,3,4,5,6,7,8,9")
        self.assertEqual(k.shape, (3, 3))
        for bad in ("1,2,3", "nan,0,0,0,0,0,0,0,0", "inf,0,0,0,0,0,0,0,0",
                    "a,0,0,0,0,0,0,0,0", "21,0,0,0,0,0,0,0,0"):
            with self.assertRaises(ValueError):
                parse_kernel(bad)

    def test_tc_eng_10_rescale_constant_fallback(self):
        """AC9: constant raw output falls back to clipping."""
        raw = np.full((16, 16), 42.0)
        out = output_scaling(raw, "rescale")
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertTrue(np.all(out == 42.0))

    def test_tc_eng_11_single_pixel_edge_case(self):
        """AC5/AC8: single white pixel with edge kernel gives 2040 centre, -255 neighbours."""
        img = np.zeros((16, 16))
        img[8, 8] = 255.0
        raw = correlate3x3(img, PRESETS["edge"], "zero")
        self.assertLessEqual(abs(raw[8, 8] - 2040.0), 1.0)
        self.assertLessEqual(abs(raw[7, 7] + 255.0), 1.0)
        clipped = output_scaling(raw, "clip")
        self.assertEqual(clipped[8, 8], 255.0)
        self.assertEqual(clipped[7, 7], 0.0)
        resc = output_scaling(raw, "rescale")
        self.assertAlmostEqual(float(resc.max()), 255.0, places=9)
        self.assertAlmostEqual(float(resc.min()), 0.0, places=9)

    def test_tc_eng_12_loop_reference_agrees(self):
        """AC8: explicit loops agree with vectorised output for all modes."""
        rng = np.random.default_rng(12)
        for mode in ("zero", "copy_edge", "skip"):
            img = _binary(7)
            ker = rng.uniform(-3, 3, size=(3, 3))
            fast = correlate3x3(img, ker, mode)
            slow = loop_reference(img, ker, mode)
            both = np.isfinite(fast) & np.isfinite(slow)
            self.assertLessEqual(np.max(np.abs(fast[both] - slow[both])), 1e-9)
            self.assertTrue(np.array_equal(np.isnan(fast), np.isnan(slow)))

    def test_kernel_sum_note_brightness(self):
        """AC7: brightness message names the sum."""
        self.assertIn("keeps", kernel_sum_note(1.0))
        self.assertIn("dark", kernel_sum_note(0.0))


if __name__ == "__main__":
    unittest.main()
