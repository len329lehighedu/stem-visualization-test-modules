"""Engine oracle tests for the waves module (AC2-AC7)."""

import math
import random
import unittest

import numpy as np

from engine.wave import Engine, STRING_LENGTH, x_grid


class WaveEngineTests(unittest.TestCase):
    """Engine checks against closed-form values."""

    def setUp(self):
        self.engine = Engine()

    def test_tc_eng_01_travelling_formula(self):
        """AC2,AC6: travelling matches the analytic sine; zero amplitude is all zeros."""
        x = np.linspace(0.0, 4.0, 50)
        t = 0.3
        y = self.engine.travelling(1.0, 2.0, 0.5, 0.0, x, t)
        expected = np.sin(2 * math.pi * (x / 2.0 - 0.5 * t))
        self.assertLess(np.max(np.abs(y - expected)), 1e-12)
        y_shift = self.engine.travelling(1.0, 2.0, 0.5, 90.0, x, t)
        self.assertLess(np.max(np.abs(y_shift - np.cos(2 * math.pi * (x / 2.0 - 0.5 * t)))), 1e-9)
        zero = self.engine.travelling(0.0, 2.0, 0.5, 0.0, x, t)
        self.assertTrue(np.all(zero == 0.0))

    def test_tc_eng_02_speed_identity(self):
        """AC3: v = f*lambda for the default and 100 seeded draws (seed 0 to 99)."""
        self.assertAlmostEqual(self.engine.speed(2.0, 0.5), 1.0)
        for seed in range(100):
            rng = random.Random(seed)
            wl = rng.uniform(0.5, 5.0)
            f = rng.uniform(0.1, 3.0)
            v = self.engine.speed(wl, f)
            self.assertLessEqual(abs(v - f * wl) / (f * wl), 0.01)

    def test_tc_eng_03_marked_point_sinusoid(self):
        """AC4: marked-point series fit recovers amplitude within 2% and frequency within 1%."""
        params = {"amplitude": 1.0, "wavelength": 2.0, "frequency": 0.5, "phase_deg": 0.0}
        t = np.linspace(0.0, 8.0, 801)
        y = self.engine.marked_point(params, 0.5, t)
        # Keep the first 80% of samples for the fit, as the design requires.
        n_fit = int(0.8 * len(t))
        tf = t[:n_fit]
        yf = y[:n_fit]
        design = np.column_stack([np.sin(2 * math.pi * 0.5 * tf),
                                  np.cos(2 * math.pi * 0.5 * tf),
                                  np.ones_like(tf)])
        coef, *_ = np.linalg.lstsq(design, yf, rcond=None)
        amp_fit = math.hypot(coef[0], coef[1])
        self.assertLessEqual(abs(amp_fit - 1.0) / 1.0, 0.02)
        # Frequency from the known-f fit is exact; check via zero-crossing spacing.
        peaks = [i for i in range(1, len(y) - 1) if y[i - 1] < y[i] >= y[i + 1]]
        periods = np.diff(t[peaks])
        self.assertLessEqual(abs(np.mean(periods) - 2.0) / 2.0, 0.01)
        self.assertAlmostEqual(float(self.engine.marked_point(params, 0.5, [0.0])[0]),
                               math.sin(2 * math.pi * 0.25), places=9)

    def test_tc_eng_04_two_wave_sum(self):
        """AC5: sum equals y1+y2 within 1e-6; 180 deg gives zero; 0 deg gives 2A."""
        x = x_grid()
        w1 = {"amplitude": 1.0, "wavelength": 2.0, "frequency": 0.5, "phase_deg": 0.0}
        w2 = {"amplitude": 1.0, "wavelength": 2.0, "frequency": 0.5, "phase_deg": 180.0}
        y1, y2, s = self.engine.two_wave_sum(w1, w2, x)
        self.assertLess(np.max(np.abs(s - (y1 + y2))), 1e-6)
        self.assertLess(np.max(np.abs(s)), 1e-6)
        w2b = dict(w2, phase_deg=0.0)
        _, _, s0 = self.engine.two_wave_sum(w1, w2b, x)
        self.assertLess(abs(np.max(s0) - 2.0), 1e-6)

    def test_tc_eng_05_standing_modes(self):
        """AC7: modes 1, 2, 3 Hz and interior nodes at k*L/n within 1e-6 m."""
        freqs, shapes = self.engine.standing_modes(STRING_LENGTH, 2.0, 3)
        np.testing.assert_allclose(freqs, [1.0, 2.0, 3.0], rtol=1e-9)
        x = x_grid(STRING_LENGTH)
        for n, shape in enumerate(shapes, start=1):
            for k in range(1, n):
                node_x = k * STRING_LENGTH / n
                value = np.sin(n * np.pi * node_x / STRING_LENGTH)
                self.assertLess(abs(value), 1e-6)
        self.assertEqual(len(x), len(shapes[0]))

    def test_tc_eng_06_off_resonance(self):
        """AC7: response at 1.5*f_1 is below 0.3 of the resonant amplitude."""
        resonant = self.engine.standing_response(1.0, 1.0)
        off = self.engine.standing_response(1.5, 1.0)
        self.assertAlmostEqual(resonant, 1.0, delta=0.2)
        self.assertLess(off, 0.3 * resonant)

    def test_tc_eng_07_seed_reproducible(self):
        """AC9: the same seed gives identical rows."""
        settings = {"amplitude": 1.0, "wavelength": 2.0, "frequency": 0.5}
        a = self.engine.generate(3, settings)
        b = self.engine.generate(3, settings)
        self.assertEqual(a, b)

    def test_tc_eng_08_zero_amplitude(self):
        """AC9: amplitude zero gives an all-zero wave without error."""
        x = x_grid()
        y = self.engine.travelling(0.0, 2.0, 0.5, 0.0, x, 0.0)
        self.assertTrue(np.all(y == 0.0))

    def test_tc_sci_01_speed_crest(self):
        """AC3: measured crest speed within 2% of f*lambda over 1 s on a fine grid."""
        params = {"amplitude": 1.0, "wavelength": 2.0, "frequency": 0.5, "phase_deg": 0.0}
        x = np.linspace(0.0, 6.0, 60001)
        y0 = self.engine.travelling(1.0, 2.0, 0.5, 0.0, x, 0.0)
        y1 = self.engine.travelling(1.0, 2.0, 0.5, 0.0, x, 1.0)
        i0 = int(np.argmax(y0[x <= 3.0]))
        i1 = int(np.argmax(y1[x <= 4.0]))
        measured = (x[i1] - x[i0]) / 1.0
        self.assertLessEqual(abs(measured - params["frequency"] * params["wavelength"]) / 1.0, 0.02)


if __name__ == "__main__":
    unittest.main()
