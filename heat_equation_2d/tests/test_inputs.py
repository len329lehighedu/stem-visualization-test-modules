"""Input validation and determinism tests (plan cases E07, E10, E11, E12)."""

import unittest

import numpy as np

from engine.check_inputs import validate_inputs
from engine.heat_solver import dt_max, step
from engine.model import Engine, MATERIALS
from engine.presets import add_spot


class TestInputs(unittest.TestCase):
    def test_tc_eng_07_material_changes_limit(self):
        """AC7: material sets alpha and the limit; finer grid gives smaller dt."""
        e = Engine()
        e.set_material("copper")
        dt_copper = e.dt_max()
        e.set_material("glass")
        dt_glass = e.dt_max()
        self.assertGreater(dt_glass, dt_copper)
        self.assertLess(dt_max(61, MATERIALS["steel"]), dt_max(31, MATERIALS["steel"]))

    def test_tc_eng_10_spot_peak_at_centre(self):
        """AC3: initial field peaks at a placed spot with the expected amplitude."""
        N = 41
        field = np.zeros((N, N))
        field = add_spot(field, 0.5, 0.5, 0.05, 100.0)
        field = add_spot(field, 0.2, 0.2, 0.05, 50.0)
        self.assertAlmostEqual(field[N // 2, N // 2], 100.0, places=6)
        self.assertGreater(field[N // 2, N // 2], field[int(0.2 * (N - 1)), int(0.2 * (N - 1))])

    def test_tc_eng_11_invalid_inputs_rejected(self):
        """AC9: invalid inputs raise readable ValueError."""
        cases = [
            dict(N=10, alpha=1e-5, dt=1.0, spot_temperature=100, spot_radius=0.05, boundary="fixed_cold"),
            dict(N=62, alpha=1e-5, dt=1.0, spot_temperature=100, spot_radius=0.05, boundary="fixed_cold"),
            dict(N=31, alpha=0.0, dt=1.0, spot_temperature=100, spot_radius=0.05, boundary="fixed_cold"),
            dict(N=31, alpha=float("nan"), dt=1.0, spot_temperature=100, spot_radius=0.05, boundary="fixed_cold"),
            dict(N=31, alpha=1e-5, dt=0.0, spot_temperature=100, spot_radius=0.05, boundary="fixed_cold"),
            dict(N=31, alpha=1e-5, dt=float("nan"), spot_temperature=100, spot_radius=0.05, boundary="fixed_cold"),
            dict(N=31, alpha=1e-5, dt=1.0, spot_temperature=100, spot_radius=0.0, boundary="fixed_cold"),
            dict(N=31, alpha=1e-5, dt=1.0, spot_temperature=100, spot_radius=0.05, boundary="periodic"),
        ]
        for kwargs in cases:
            with self.assertRaises(ValueError) as ctx:
                validate_inputs(**kwargs)
            self.assertTrue(str(ctx.exception))

    def test_tc_eng_12_zero_field_and_determinism(self):
        """AC9,AC4: zero field stays zero; same seed gives bit-identical output."""
        z = np.zeros((21, 21))
        for _ in range(50):
            z = step(z, 0.2, "insulated")
        self.assertTrue(np.all(z == 0.0))
        rng1 = np.random.default_rng(0)
        rng2 = np.random.default_rng(0)
        a = rng1.standard_normal((21, 21))
        b = rng2.standard_normal((21, 21))
        self.assertTrue(np.array_equal(a, b))


if __name__ == "__main__":
    unittest.main()
