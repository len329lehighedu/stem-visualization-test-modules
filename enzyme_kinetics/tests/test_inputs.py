"""AC6, AC8: input validation tests."""
import unittest

from engine import check_inputs


class TestInputs(unittest.TestCase):
    def test_t_eng_14_invalid_settings_raise(self):
        """AC6: each invalid setting raises ValueError with readable text."""
        cases = [
            dict(S=[0.0, 1.0]), dict(S=[-1.0]), dict(n_points=3), dict(ki=0.0),
            dict(I=-1.0), dict(vmax=0.0), dict(km=-2.0), dict(noise_sd=-0.1),
        ]
        for kwargs in cases:
            with self.assertRaises(ValueError) as ctx:
                check_inputs.validate(**kwargs)
            self.assertTrue(str(ctx.exception))

    def test_t_eng_17_sketch_validation(self):
        """AC8, AC6: valid sketch returned in order; bad sketches rejected."""
        S, v = check_inputs.validate_sketch([1.0, 2.0], [3.0, 4.0])
        self.assertEqual(list(S), [1.0, 2.0])
        self.assertEqual(list(v), [3.0, 4.0])
        for S_bad, v_bad in ([[0.0], [1.0]], [[1.0], [-1.0]], [[float("nan")], [1.0]],
                             [[], []], [["a"], [1.0]]):
            with self.assertRaises(ValueError):
                check_inputs.validate_sketch(S_bad, v_bad)

    def test_t_eng_13_design_grid(self):
        """AC7: each design gives positive S; low-only <= 0.5 Km; high-only >= 5 Km."""
        from engine import simulate
        for design in simulate.DESIGNS:
            S = simulate.substrate_grid(design, 10.0, 8)
            self.assertEqual(len(S), 8)
            self.assertTrue((S > 0).all())
        self.assertLessEqual(simulate.substrate_grid("low only", 10.0, 8).max(), 5.0)
        self.assertGreaterEqual(simulate.substrate_grid("high only", 10.0, 8).min(), 50.0)


if __name__ == "__main__":
    unittest.main()
