"""Pendulum periods: small-angle formula, exact period via the complete elliptic integral.

No Bokeh imports here, so the science can be tested on its own.
"""
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import ellipk

from engine.validate import validate_angle, validate_length, validate_tolerance

G = 9.81  # m/s^2, fixed
ANGLE_MIN_DEG = 1.0
ANGLE_MAX_DEG = 170.0
ODE_RTOL = 1e-9
ODE_ATOL = 1e-11


def small_angle_period(length_m: float) -> float:
    """Small-angle period 2*pi*sqrt(L/g) in seconds; independent of amplitude."""
    length_m = validate_length(length_m)
    return 2.0 * math.pi * math.sqrt(length_m / G)


def true_period(length_m: float, theta0_deg: float) -> float:
    """Exact period 4*sqrt(L/g)*K(m), m = sin^2(theta0/2), in seconds.

    scipy's ellipk takes the parameter m (not the modulus k), so m is passed directly.
    """
    length_m = validate_length(length_m)
    theta0_deg = validate_angle(theta0_deg)
    m = math.sin(math.radians(theta0_deg) / 2.0) ** 2
    return 4.0 * math.sqrt(length_m / G) * float(ellipk(m))


def percent_error(length_m: float, theta0_deg: float) -> float:
    """Signed percent error 100*(T0 - T)/T relative to the true period.

    Negative because T0 < T for any non-zero angle. Not clamped: the real value is reported.
    """
    t_small = small_angle_period(length_m)
    t_true = true_period(length_m, theta0_deg)
    return 100.0 * (t_small - t_true) / t_true


def angle_grid() -> np.ndarray:
    """Angles 1..170 degrees in 1 degree steps (170 finite values)."""
    return np.arange(ANGLE_MIN_DEG, ANGLE_MAX_DEG + 0.5, 1.0)


def _error_for_limit(theta_deg: float) -> float:
    """Relative error |T0/T - 1| for L=1 at the given angle (length cancels)."""
    t_true = true_period(1.0, theta_deg)
    t_small = small_angle_period(1.0)
    return abs(t_small / t_true - 1.0)


def limit_angle(tolerance_pct: float) -> float:
    """Largest angle (degrees) whose small-angle error is at most tolerance_pct.

    The error is monotonic in angle, so the root is unique (brentq). If even
    170 degrees is within tolerance, the cap 170 is returned.
    """
    tolerance_pct = validate_tolerance(tolerance_pct)
    target = tolerance_pct / 100.0
    if _error_for_limit(ANGLE_MAX_DEG) <= target:
        return ANGLE_MAX_DEG
    if _error_for_limit(ANGLE_MIN_DEG) >= target:
        return ANGLE_MIN_DEG
    return float(
        brentq(lambda th: _error_for_limit(th) - target, ANGLE_MIN_DEG, ANGLE_MAX_DEG, xtol=1e-10)
    )


def _rhs(_t, y):
    """Right-hand side of theta'' = -(g/L) sin(theta) for L=g=1 scaled by caller."""
    return [y[1], -math.sin(y[0])]


def animate_trajectories(length_m: float, theta0_deg: float, n_periods: float = 3.0):
    """Integrate the true and small-angle pendulums from rest.

    Returns (t, theta_true_deg, theta_small_deg) arrays. The true pendulum solves
    theta'' = -(g/L) sin(theta); the small-angle model is theta0*cos(w0 t).
    """
    length_m = validate_length(length_m)
    theta0_deg = validate_angle(theta0_deg)
    theta0 = math.radians(theta0_deg)
    omega_sq = G / length_m
    omega0 = math.sqrt(omega_sq)
    t_end = n_periods * small_angle_period(length_m)

    def rhs(_t, y):
        return [y[1], -omega_sq * math.sin(y[0])]

    sol = solve_ivp(
        rhs,
        (0.0, t_end),
        [theta0, 0.0],
        method="DOP853",
        rtol=ODE_RTOL,
        atol=ODE_ATOL,
        dense_output=False,
        max_step=t_end / 2000.0,
    )
    t = sol.t
    theta_true = np.degrees(sol.y[0])
    theta_small = np.degrees(theta0 * np.cos(omega0 * t))
    return t, theta_true, theta_small


def downsample(t: np.ndarray, *series: np.ndarray, max_points: int = 5000):
    """Thin arrays to at most max_points for display only."""
    n = len(t)
    if n <= max_points:
        return (t, *series)
    idx = np.linspace(0, n - 1, max_points).astype(int)
    return (t[idx], *[s[idx] for s in series])


class Engine:
    """Thin facade used by the tabs; holds no mutable state."""

    small_angle_period = staticmethod(small_angle_period)
    true_period = staticmethod(true_period)
    percent_error = staticmethod(percent_error)
    angle_grid = staticmethod(angle_grid)
    limit_angle = staticmethod(limit_angle)
    animate_trajectories = staticmethod(animate_trajectories)
    downsample = staticmethod(downsample)
    validate_length = staticmethod(validate_length)
    validate_angle = staticmethod(validate_angle)
    validate_tolerance = staticmethod(validate_tolerance)
