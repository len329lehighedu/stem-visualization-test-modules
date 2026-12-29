"""Independent reference for the true period, used by tests and status checks only.

Never called on the ellipk path. Two methods: direct integration of
theta'' = -sin(theta) with a terminal event at the first theta' = 0 crossing,
and the arithmetic-geometric mean identity T = T0 / AGM(1, cos(theta0/2)).
"""
import math

import numpy as np
from scipy.integrate import solve_ivp


def oracle_true_period(theta0_deg: float) -> float:
    """Period for L = g = 1 from the first theta' = 0 crossing; period = 2 * crossing time.

    Integrates theta'' = -sin(theta) from rest at theta0. The quarter period is the
    time when the velocity first returns to zero, which is the turning point.
    """
    if not (1.0 <= theta0_deg <= 170.0):
        raise ValueError("Oracle angle must be between 1 and 170 degrees.")
    theta0 = math.radians(theta0_deg)

    def rhs(_t, y):
        return [y[1], -math.sin(y[0])]

    def turning(_t, y):
        return y[1]

    turning.terminal = True
    # Velocity starts at zero and becomes negative (theta'' < 0 at theta0 > 0). The first
    # zero where velocity rises from negative to positive is the bottom of the swing, at
    # half a period. Requiring direction=+1 skips the zero at t=0, which otherwise
    # terminates the integration immediately and gives a period of zero.
    turning.direction = 1

    sol = solve_ivp(
        rhs,
        (0.0, 20.0),
        [theta0, 0.0],
        method="DOP853",
        rtol=1e-12,
        atol=1e-12,
        events=turning,
        first_step=1e-6,
    )
    if sol.t_events[0].size == 0:
        raise RuntimeError("Oracle integration found no turning point.")
    t_half = float(sol.t_events[0][0])
    return 2.0 * t_half


def _agm(a: float, b: float) -> float:
    """Arithmetic-geometric mean by iteration."""
    for _ in range(200):
        a, b = 0.5 * (a + b), math.sqrt(a * b)
        if abs(a - b) < 1e-16 * a:
            break
    return a


def agm_period(theta0_deg: float) -> float:
    """Exact period for L = g = 1 via T = T0 / AGM(1, cos(theta0/2)), with T0 = 2*pi."""
    theta0 = math.radians(theta0_deg)
    t0 = 2.0 * math.pi
    return t0 / _agm(1.0, math.cos(theta0 / 2.0))


def oracle_error_curve(angles_deg: np.ndarray) -> np.ndarray:
    """Signed percent error (L = g = 1) from the integration oracle at given angles."""
    out = np.empty(len(angles_deg))
    for i, th in enumerate(angles_deg):
        t_true = oracle_true_period(float(th))
        t_small = 2.0 * math.pi
        out[i] = 100.0 * (t_small - t_true) / t_true
    return out
