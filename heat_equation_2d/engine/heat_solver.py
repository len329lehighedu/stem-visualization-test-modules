"""Explicit FTCS heat solver on a square grid (pure numpy, no Bokeh).

Update: T_new = T + r*(T_E + T_W + T_N + T_S - 4T), r = alpha*dt/dx^2.
Stability of the explicit scheme in 2D requires r <= 1/4.
"""

import numpy as np

L_DEFAULT = 0.1
DIVERGENCE_LIMIT = 1e100


def grid_spacing(N, L=L_DEFAULT):
    """Node spacing dx = L/(N-1) for N nodes per side including boundary."""
    if N < 2:
        raise ValueError("grid size must be at least 2")
    return L / (N - 1)


def dt_max(N, alpha, L=L_DEFAULT):
    """Explicit stability limit dx^2 / (4 alpha)."""
    if alpha <= 0:
        raise ValueError("diffusivity must be positive")
    dx = grid_spacing(N, L)
    return dx * dx / (4.0 * alpha)


def r_number(alpha, dt, N, L=L_DEFAULT):
    """Dimensionless step r = alpha*dt/dx^2."""
    dx = grid_spacing(N, L)
    return alpha * dt / (dx * dx)


def step(field, r, boundary):
    """Advance one explicit step.

    boundary 'fixed_cold': edge nodes held at 0 (Dirichlet).
    boundary 'insulated': ghost nodes mirror the edge, so the normal gradient is 0 (Neumann).
    """
    T = np.asarray(field, dtype=np.float64)
    if boundary == "fixed_cold":
        P = np.zeros((T.shape[0] + 2, T.shape[1] + 2))
        P[1:-1, 1:-1] = T
    elif boundary == "insulated":
        # Mirror about the edge node (ghost = neighbour inside). Edge padding would
        # give a first-order zero-flux edge and a ~7% error in the Neumann decay rate.
        P = np.pad(T, 1, mode="reflect")
    else:
        raise ValueError("boundary must be 'fixed_cold' or 'insulated'")
    lap = (P[2:, 1:-1] + P[:-2, 1:-1] + P[1:-1, 2:] + P[1:-1, :-2]
           - 4.0 * P[1:-1, 1:-1])
    new = T + r * lap
    if boundary == "fixed_cold":
        new[0, :] = 0.0
        new[-1, :] = 0.0
        new[:, 0] = 0.0
        new[:, -1] = 0.0
    return new


def is_diverged(field):
    """True when the field is non-finite or exceeds the divergence limit."""
    if not np.all(np.isfinite(field)):
        return True
    return float(np.max(np.abs(field))) > DIVERGENCE_LIMIT


def max_abs(field):
    """Maximum absolute temperature."""
    return float(np.max(np.abs(field)))


def total_heat(field):
    """Sum of temperatures over all nodes (proportional to total heat)."""
    return float(np.sum(field))


def sign_alternation(field):
    """Fraction of neighbouring node pairs whose signs are opposite.

    A checkerboard gives values near 1; smooth fields give values near 0.
    """
    T = np.asarray(field)
    sx = np.sign(T[:, 1:]) * np.sign(T[:, :-1])
    sy = np.sign(T[1:, :]) * np.sign(T[:-1, :])
    pairs = sx.size + sy.size
    if pairs == 0:
        return 0.0
    return float((np.sum(sx < 0) + np.sum(sy < 0)) / pairs)


def checkerboard_energy_fraction(field):
    """Fraction of field energy in the highest-frequency checkerboard mode."""
    T = np.asarray(field, dtype=np.float64)
    sign = np.indices(T.shape).sum(axis=0) % 2
    checker = np.where(sign == 0, 1.0, -1.0)
    total = float(np.sum(T * T))
    if total == 0.0:
        return 0.0
    proj = float(np.sum(T * checker)) / float(np.sum(checker * checker))
    return float(proj * proj * np.sum(checker * checker) / total)
