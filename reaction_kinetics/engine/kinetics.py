"""Integrated rate laws, linearized plots and order identification.

Orders 0, 1 and 2 with a single reactant A. Linearizations: [A] vs t is
straight for zero order, ln[A] vs t for first order, 1/[A] vs t for second.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import linregress

from engine.validate import validate_inputs
from engine.arrhenius import rate_constant, arrhenius_fit

CLIP_FLOOR = 1e-6
ORDER_NAMES = {0: "zero", 1: "first", 2: "second"}
SPAN_HALF_LIVES = 3.0


class Engine:
    """Stateless facade over the engine functions, shared by all tabs."""

    def rate_curve(self, order, a0, k, t_end, n=25):
        return rate_curve(order, a0, k, t_end, n)

    def add_noise(self, a, sd, seed=42):
        return add_noise(a, sd, seed)

    def linearized(self, t, a, order):
        return linearized(t, a, order)

    def identify_order(self, t, a):
        return identify_order(t, a)

    def half_life(self, order, a0, k):
        return half_life(order, a0, k)

    def rate_constant(self, temperature_k, ea_kj, pre_exp):
        return rate_constant(temperature_k, ea_kj, pre_exp)

    def arrhenius_fit(self, ea_kj, pre_exp, temps=(280, 295, 310, 325, 340)):
        return arrhenius_fit(ea_kj, pre_exp, temps)


def span_end(order, a0, k):
    """Time span of about three half-lives for the given order.

    Zero order is run to 0.9 depletion so the curve stays positive.
    """
    if order == 0:
        return 0.9 * a0 / k
    return SPAN_HALF_LIVES * half_life(order, a0, k)


def rate_curve(order, a0, k, t_end, n=25):
    """Exact concentration curve on a uniform grid of n points from 0 to t_end.

    Zero order: [A] = max(A0 - k t, 0). First: A0 exp(-k t). Second: 1/(1/A0 + k t).
    """
    validate_inputs(a0=a0, k=k, t_end=t_end)
    if order not in (0, 1, 2):
        raise ValueError("order must be 0, 1 or 2")
    t = np.linspace(0.0, float(t_end), int(n))
    if order == 0:
        a = np.maximum(a0 - k * t, 0.0)
    elif order == 1:
        a = a0 * np.exp(-k * t)
    else:
        a = 1.0 / (1.0 / a0 + k * t)
    return t, a


def add_noise(a, sd, seed=42):
    """Add Gaussian noise (absolute sd) and clip non-positive values to the floor.

    Returns the noisy curve and the number of points that were clipped.
    """
    validate_inputs(noise=sd)
    a = np.asarray(a, dtype=float)
    if sd == 0:
        return a.copy(), 0
    rng = np.random.default_rng(seed)
    noisy = a + rng.normal(0.0, sd, size=a.shape)
    dropped = int(np.sum(noisy <= CLIP_FLOOR))
    return np.maximum(noisy, CLIP_FLOOR), dropped


def _transform(a, order):
    """Return the y-series for the linearization of the given order."""
    a = np.maximum(np.asarray(a, dtype=float), CLIP_FLOOR)
    if order == 0:
        return a
    if order == 1:
        return np.log(a)
    return 1.0 / a


def _line(t, y):
    """Least-squares line with slope, intercept and R-squared."""
    res = linregress(t, y)
    return {
        "slope": float(res.slope),
        "intercept": float(res.intercept),
        "r2": float(res.rvalue ** 2),
    }


def linearized(t, a, order):
    """Return the y-values of the three linearizations and the fit for the chosen order.

    Keys: 'conc', 'ln', 'inv' each with 'y' and 'fit' (slope, intercept, r2);
    'fit_y' is the fitted line values on t for the chosen order plot.
    """
    validate_inputs(order=order)
    t = np.asarray(t, dtype=float)
    a = np.asarray(a, dtype=float)
    series = {
        "conc": np.maximum(a, CLIP_FLOOR),
        "ln": np.log(np.maximum(a, CLIP_FLOOR)),
        "inv": 1.0 / np.maximum(a, CLIP_FLOOR),
    }
    out = {}
    for key, y in series.items():
        fit = _line(t, y)
        out[key] = {
            "y": y,
            "fit": fit,
            "fit_y": fit["intercept"] + fit["slope"] * t,
        }
    chosen = {0: "conc", 1: "ln", 2: "inv"}[order]
    out["chosen"] = chosen
    out["t"] = t
    return out


def identify_order(t, a):
    """R-squared of each order's straight-line plot, the best order and a spread warning.

    The warning is raised when best and second-best R-squared differ by under 0.01.
    """
    t = np.asarray(t, dtype=float)
    a = np.asarray(a, dtype=float)
    r2 = {}
    for order in (0, 1, 2):
        r2[order] = _line(t, _transform(a, order))["r2"]
    ranked = sorted(r2.items(), key=lambda kv: kv[1], reverse=True)
    best = ranked[0][0]
    gap = ranked[0][1] - ranked[1][1]
    return {
        "r2": r2,
        "best": best,
        "gap": float(gap),
        "warning": bool(gap < 0.01),
    }


def half_life(order, a0, k):
    """Half-life: A0/(2k) for zero, ln2/k for first, 1/(k A0) for second order."""
    validate_inputs(a0=a0, k=k)
    if order == 0:
        return a0 / (2.0 * k)
    if order == 1:
        return float(np.log(2.0) / k)
    if order == 2:
        return 1.0 / (k * a0)
    raise ValueError("order must be 0, 1 or 2")
