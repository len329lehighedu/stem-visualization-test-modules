"""Built-in dynamical systems with closed-form right-hand sides and true coefficients."""
import numpy as np
from scipy.integrate import solve_ivp

MU = 2.0
K_SPRING = 4.0
C_SPRING = 0.4
SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0

SYSTEMS = {
    "van_der_pol": {
        "dim": 2, "names": ["x", "y"], "dt": 0.01, "duration": 20.0,
        "x0": np.array([2.0, 0.0]), "degree": 3,
    },
    "damped_spring": {
        "dim": 2, "names": ["x", "v"], "dt": 0.01, "duration": 20.0,
        "x0": np.array([2.0, 0.0]), "degree": 3,
    },
    "lorenz": {
        "dim": 3, "names": ["x", "y", "z"], "dt": 0.005, "duration": 10.0,
        "x0": np.array([-8.0, 7.0, 27.0]), "degree": 2,
    },
}


def rhs(system, state):
    """Right-hand side of a built-in system at one state vector."""
    if system == "van_der_pol":
        x, y = state
        return np.array([y, MU * (1 - x * x) * y - x])
    if system == "damped_spring":
        x, v = state
        return np.array([v, -K_SPRING * x - C_SPRING * v])
    if system == "lorenz":
        x, y, z = state
        return np.array([SIGMA * (y - x), RHO * x - x * z - y, x * y - BETA * z])
    raise ValueError(f"unknown system: {system}")


def rhs_matrix(system, states):
    """Vectorised right-hand side over an (N, d) state array."""
    states = np.asarray(states, dtype=float)
    if system == "van_der_pol":
        x, y = states[:, 0], states[:, 1]
        return np.column_stack([y, MU * (1 - x * x) * y - x])
    if system == "damped_spring":
        x, v = states[:, 0], states[:, 1]
        return np.column_stack([v, -K_SPRING * x - C_SPRING * v])
    if system == "lorenz":
        x, y, z = states[:, 0], states[:, 1], states[:, 2]
        return np.column_stack([SIGMA * (y - x), RHO * x - x * z - y, x * y - BETA * z])
    raise ValueError(f"unknown system: {system}")


def true_coefficients(system, term_names):
    """True coefficient matrix Xi (terms x states) aligned to term_names.

    Terms not in the true law get zero. Names follow engine.library naming.
    """
    spec = {
        "van_der_pol": {"x": {"y": 1.0},
                        "y": {"y": 2.0, "x^2 y": -2.0, "x": -1.0}},
        "damped_spring": {"x": {"v": 1.0},
                          "v": {"x": -4.0, "v": -0.4}},
        "lorenz": {"x": {"x": -10.0, "y": 10.0},
                   "y": {"x": 28.0, "y": -1.0, "x z": -1.0},
                   "z": {"x y": 1.0, "z": -BETA}},
    }[system]
    state_names = SYSTEMS[system]["names"]
    coef = np.zeros((len(term_names), len(state_names)))
    for j, state in enumerate(state_names):
        for term, value in spec[state].items():
            if term in term_names:
                coef[term_names.index(term), j] = value
    return coef


def initial_conditions(system):
    """Three new starting points for testing, distinct from the training start."""
    if system == "lorenz":
        return [np.array([5.0, -5.0, 20.0]), np.array([-3.0, -8.0, 25.0]),
                np.array([10.0, 10.0, 15.0])]
    return [np.array([1.0, 1.0]), np.array([-1.5, 0.5]), np.array([0.5, -2.0])]


def simulate_true(system, x0, t_eval):
    """Integrate the true system with the same integrator settings used for the found model."""
    sol = solve_ivp(lambda t, s: rhs(system, s), (t_eval[0], t_eval[-1]),
                    np.asarray(x0, dtype=float), t_eval=t_eval,
                    method="RK45", rtol=1e-8, atol=1e-10)
    if not sol.success:
        raise RuntimeError(f"true system integration failed: {sol.message}")
    return sol.y.T


def generate(system, seed):
    """Noise-free trajectory of a built-in system, fixed initial condition.

    The seed only matters through the noise added later; the initial
    condition is fixed so the trajectory is reproducible.
    """
    spec = SYSTEMS[system]
    n = int(round(spec["duration"] / spec["dt"])) + 1
    t = np.linspace(0.0, spec["duration"], n)
    states = simulate_true(system, spec["x0"], t)
    return t, states
