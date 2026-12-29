"""Analytic final-size relation used as the reference and by the oracle."""
import math

from scipy.optimize import brentq


def final_size(r0, s0=1.0):
    """Root z in (0, 1] of z = s0 (1 - exp(-r0 z)); zero when r0 * s0 <= 1."""
    if r0 * s0 <= 1.0:
        return 0.0

    def f(z):
        return z - s0 * (1.0 - math.exp(-r0 * z))

    return brentq(f, 1e-12, 1.0)
