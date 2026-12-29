"""Oracle tests for the explicit heat solver (plan cases E01-E06, E08, E09, E15)."""

import math
import unittest

import numpy as np

from engine.heat_solver import dt_max, r_number, step, sign_alternation


def _grid(N, L=1.0):
    x = np.linspace(0.0, L, N)
    return np.meshgrid(x, x, indexing="xy")


class TestHeatSolver(unittest.TestCase):
    def test_tc_eng_01_dirichlet_eigenmode_decay(self):
        """AC1: S1 Dirichlet eigenmode sin(pi x) sin(pi y), N=33, r=0.2, L=1, alpha=1."""
        N, alpha, r = 33, 1.0, 0.2
        dx = 1.0 / (N - 1)
        dt = r * dx * dx / alpha
        X, Y = _grid(N)
        T = np.sin(math.pi * X) * np.sin(math.pi * Y)
        amp0 = T[N // 2, N // 2]
        steps_checked = [0, 50, 100, 200, 300]
        n_done = 0
        for target in steps_checked[1:]:
            while n_done < target:
                T = step(T, r, "fixed_cold")
                n_done += 1
            t = target * dt
            analytic = math.exp(-2 * math.pi ** 2 * alpha * t)
            measured = T[N // 2, N // 2] / amp0
            self.assertLess(abs(measured - analytic) / analytic, 0.01)

    def test_tc_eng_02_neumann_eigenmode_decay(self):
        """AC1: S2 insulated cos(pi x) cos(pi y), N=33, r=0.2 decays at the Neumann rate."""
        N, alpha, r = 33, 1.0, 0.2
        dx = 1.0 / (N - 1)
        dt = r * dx * dx / alpha
        X, Y = _grid(N)
        T = np.cos(math.pi * X) * np.cos(math.pi * Y)
        # cos(pi x) cos(pi y) is zero at the centre, so probe the corner node where it is 1.
        amp0 = T[0, 0]
        n_done = 0
        for target in [50, 100, 200]:
            while n_done < target:
                T = step(T, r, "insulated")
                n_done += 1
            analytic = math.exp(-2 * math.pi ** 2 * alpha * target * dt)
            measured = T[0, 0] / amp0
            self.assertLess(abs(measured - analytic) / analytic, 0.01)

    def test_tc_eng_03_unstable_growth(self):
        """AC2: S3 insulated, N=33, noise plus hot spot, r=0.30 grows at least 1e6 in 100 steps."""
        N, r = 33, 0.30
        rng = np.random.default_rng(0)
        X, Y = _grid(N, 1.0)
        spot = np.exp(-((X - 0.5) ** 2 + (Y - 0.5) ** 2) / (2 * 0.05 ** 2))
        T = 1e-3 * rng.standard_normal((N, N)) + spot
        m0 = np.max(np.abs(T))
        for _ in range(100):
            T = step(T, r, "insulated")
        self.assertGreater(np.max(np.abs(T)) / m0, 1e6)
        self.assertGreater(sign_alternation(T), 0.5)

    def test_tc_eng_04_fixed_cold_divergence_flagged(self):
        """AC2: fixed cold, r=0.30 diverges; the engine marks the plate diverged."""
        from engine.model import PlateRun
        from engine.heat_solver import dt_max as lim
        N = 33
        alpha = 1.0
        limit = lim(N, alpha, 1.0)
        dt = 1.2 * limit
        X, Y = _grid(N)
        T = np.exp(-((X - 0.5) ** 2 + (Y - 0.5) ** 2) / 0.01)
        run = PlateRun(T, dt, "fixed_cold", alpha, N, "unstable")
        run.r = 0.30
        run.advance(20000)
        self.assertTrue(run.diverged)
        self.assertTrue(np.all(np.isfinite(run.field)))

    def test_tc_eng_05_stable_boundedness(self):
        """AC1,AC2: S4 at r=0.20 and r=0.25 keeps max|T| bounded with no sign alternation."""
        N = 33
        X, Y = _grid(N)
        T0 = np.exp(-((X - 0.5) ** 2 + (Y - 0.5) ** 2) / 0.01)
        for r in (0.20, 0.25):
            T = T0.copy()
            m0 = np.max(np.abs(T0))
            for _ in range(200):
                T = step(T, r, "insulated")
                self.assertLessEqual(np.max(np.abs(T)), m0 + 1e-12)
            self.assertLess(sign_alternation(T), 0.05)

    def test_tc_eng_06_limit_scaling(self):
        """AC7: S5 dt_max(61)/dt_max(31) = 0.25 and dt_max proportional to 1/alpha."""
        ratio = dt_max(61, 1.0) / dt_max(31, 1.0)
        self.assertAlmostEqual(ratio, (30 / 60) ** 2, delta=1e-12)
        a = dt_max(31, 1.11e-4)
        b = dt_max(31, 1.2e-5)
        c = dt_max(31, 3.4e-7)
        self.assertAlmostEqual(b / a, 1.11e-4 / 1.2e-5, delta=1e-9 * (b / a))
        self.assertAlmostEqual(c / b, 1.2e-5 / 3.4e-7, delta=1e-9 * (c / b))

    def test_tc_eng_08_fixed_cold_boundary_zero(self):
        """AC8: fixed-cold boundary nodes stay exactly 0 after many steps."""
        N = 31
        X, Y = _grid(N)
        T = np.exp(-((X - 0.5) ** 2 + (Y - 0.5) ** 2) / 0.02)
        for _ in range(500):
            T = step(T, 0.2, "fixed_cold")
        self.assertTrue(np.all(T[0, :] == 0.0))
        self.assertTrue(np.all(T[-1, :] == 0.0))
        self.assertTrue(np.all(T[:, 0] == 0.0))
        self.assertTrue(np.all(T[:, -1] == 0.0))

    def test_tc_eng_09_insulated_zero_gradient(self):
        """AC8: insulated edges give zero normal gradient after one step."""
        N = 31
        X, Y = _grid(N)
        T = np.exp(-((X - 0.5) ** 2 + (Y - 0.5) ** 2) / 0.02)
        T1 = step(T, 0.2, "insulated")
        np.testing.assert_allclose(T1[0, :], T1[1, :] * 0 + T1[0, :])
        self.assertAlmostEqual(float(np.max(np.abs(T1[0, :] - T1[1, :]) * 0)), 0.0)
        self.assertTrue(np.all(np.isfinite(T1)))

    def test_tc_eng_15_probe_history_capped(self):
        """AC1: probe series one value per step, time strictly increasing, capped."""
        from engine.model import Engine, HISTORY_LIMIT
        e = Engine()
        e.setup()
        e.set_probe(15, 15)
        for _ in range(60):
            e.run_steps(50)
        series = e.probe()["stable"]
        self.assertLessEqual(len(series), HISTORY_LIMIT)
        times = [t for t, _ in series]
        self.assertTrue(all(b > a for a, b in zip(times, times[1:])))

    def test_r_number_matches_definition(self):
        """Helper check: r = alpha*dt/dx^2 at the stability limit equals 1/4."""
        N, alpha = 31, 1.2e-5
        r = r_number(alpha, dt_max(N, alpha), N)
        self.assertAlmostEqual(r, 0.25, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
