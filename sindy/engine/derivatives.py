"""Derivative estimation: Savitzky-Golay per trajectory, and true derivatives for built-in systems."""
import numpy as np
from scipy.signal import savgol_filter

from engine.systems import rhs_matrix

POLYORDER = 3


def _odd_window(window, length):
    """Clip the window to the segment and force it odd and above the polyorder."""
    w = int(window)
    if w % 2 == 0:
        w += 1
    w = min(w, length if length % 2 == 1 else length - 1)
    w = max(w, POLYORDER + 2 if (POLYORDER + 2) % 2 == 1 else POLYORDER + 3)
    return w


def estimate_derivatives(states, t, window):
    """Savitzky-Golay first derivative of each state, same shape as states.

    The window is in samples and is clipped to the segment length, so a short
    segment still gets a valid filter. The step is taken from the mean time step.
    """
    states = np.asarray(states, dtype=float)
    t = np.asarray(t, dtype=float)
    dt = float(np.mean(np.diff(t)))
    w = _odd_window(window, states.shape[0])
    return savgol_filter(states, w, POLYORDER, deriv=1, delta=dt, axis=0, mode="interp")


def true_derivatives(system, states):
    """Analytic right-hand side evaluated at the (noise-free) states."""
    return rhs_matrix(system, states)


def relative_derivative_error(estimated, truth):
    """Pointwise relative error of the derivative magnitude against the truth."""
    scale = np.maximum(np.linalg.norm(truth, axis=1), 1e-12)
    return np.linalg.norm(estimated - truth, axis=1) / scale
