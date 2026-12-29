"""Built-in dynamical systems and trajectory generation with optional measurement noise."""
import numpy as np
from scipy.integrate import solve_ivp

T_END = 40.0
DT = 0.01
N_POINTS = 4001
T_GRID = np.linspace(0.0, T_END, N_POINTS)


def _vdp_rhs(t, x):
    x1, x2 = x
    return [x2, -x1 + x2 - x1 ** 2 * x2]


def _pendulum_rhs(t, x):
    x1, x2 = x
    return [x2, -0.2 * x2 - 4.0 * np.sin(x1)]


def _lorenz_rhs(t, x):
    x1, x2, x3 = x
    return [10.0 * (x2 - x1), x1 * (28.0 - x3) - x2, x1 * x2 - (8.0 / 3.0) * x3]


SYSTEMS = {
    "van_der_pol": {
        "rhs": _vdp_rhs,
        "ic": np.array([0.5, 0.5]),
        "names": ["x1", "x2"],
        "true": {"x1": {"x2": 1.0}, "x2": {"x1": -1.0, "x2": 1.0, "x1^2 x2": -1.0}},
    },
    "pendulum": {
        "rhs": _pendulum_rhs,
        "ic": np.array([2.0, 0.0]),
        "names": ["x1", "x2"],
        "true": {"x1": {"x2": 1.0}, "x2": {"x2": -0.2, "sin(x1)": -4.0}},
    },
    "lorenz": {
        "rhs": _lorenz_rhs,
        "ic": np.array([-8.0, 7.0, 27.0]),
        "names": ["x1", "x2", "x3"],
        "true": {
            "x1": {"x1": -10.0, "x2": 10.0},
            "x2": {"x1": 28.0, "x2": -1.0, "x1 x3": -1.0},
            "x3": {"x3": -8.0 / 3.0, "x1 x2": 1.0},
        },
    },
}


def true_rhs(system):
    """Return the closed-form right-hand side of a built-in system."""
    return SYSTEMS[system]["rhs"]


def integrate_clean(system, x0, t_grid=None):
    """Integrate the noise-free true system from x0 on t_grid with tight tolerances."""
    grid = T_GRID if t_grid is None else np.asarray(t_grid, dtype=float)
    sol = solve_ivp(true_rhs(system), (grid[0], grid[-1]), np.asarray(x0, dtype=float),
                    t_eval=grid, method="RK45", rtol=1e-10, atol=1e-12)
    if not sol.success or sol.y.shape[1] != grid.size:
        raise RuntimeError("true-system integration failed: " + str(sol.message))
    return sol.y.T


def generate_trajectory(system, noise_sd, seed):
    """Return (t, clean, observed) for a built-in system.

    Noise is additive Gaussian with sd = noise_sd * std of each state column on the
    clean trajectory, drawn from default_rng(seed). Only observations are noisy.
    """
    if system not in SYSTEMS:
        raise ValueError("unknown system: " + str(system))
    clean = integrate_clean(system, SYSTEMS[system]["ic"], T_GRID)
    observed = clean.copy()
    if noise_sd > 0:
        rng = np.random.default_rng(int(seed))
        scale = clean.std(axis=0) * float(noise_sd)
        observed = clean + rng.standard_normal(clean.shape) * scale
    return T_GRID.copy(), clean, observed
