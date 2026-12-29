"""Analytic loss landscapes with exact gradients and reference minima.

Bowl f(x)=x^2 has curvature h=2, so plain descent is stable for lr < 1.
Bumpy, plateau and valley are the teaching landscapes from the brief.
"""
import numpy as np
from scipy.optimize import minimize_scalar

BOWL_CURVATURE = 2.0
VALLEY_CURVATURE_Y = 25.0
X_DOMAIN = (-5.0, 5.0)
Y_DOMAIN = (-3.0, 3.0)
LANDSCAPES_1D = ("bowl", "bumpy", "plateau")
LANDSCAPES = ("bowl", "bumpy", "plateau", "valley")

_MINIMA_CACHE = {}


def landscape_value_and_grad(name, x, y=None):
    """Return loss and analytic gradient of a landscape.

    For 1D landscapes returns (f, f'). For the valley returns
    (f, (df/dx, df/dy)). Inputs may be floats or arrays.
    """
    if name not in LANDSCAPES:
        raise ValueError(f"unknown landscape: {name}")
    if name == "valley":
        if y is None:
            raise ValueError("valley needs both x and y")
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        f = 0.5 * x**2 + 0.5 * VALLEY_CURVATURE_Y * y**2
        return f, (x, VALLEY_CURVATURE_Y * y)
    x = np.asarray(x, dtype=float)
    if name == "bowl":
        return x**2, 2.0 * x
    if name == "bumpy":
        f = 0.05 * x**2 + 0.6 * np.sin(2.0 * x)
        g = 0.1 * x + 1.2 * np.cos(2.0 * x)
        return f, g
    # plateau well
    e = np.exp(-(x**2) / 2.0)
    return -e, x * e


def loss_curve(name, grid_x):
    """Loss values on a grid, for drawing the 1D landscape."""
    f, _ = landscape_value_and_grad(name, grid_x)
    return f


def reference_minima(name):
    """Sorted minimum positions of a 1D landscape, computed once and cached.

    A dense grid finds the basins; scipy's bounded minimiser refines each one.
    """
    if name not in LANDSCAPES_1D:
        raise ValueError("reference minima are defined for 1D landscapes only")
    if name in _MINIMA_CACHE:
        return _MINIMA_CACHE[name].copy()
    grid = np.linspace(X_DOMAIN[0], X_DOMAIN[1], 4001)
    f = loss_curve(name, grid)
    idx = np.where((f[1:-1] < f[:-2]) & (f[1:-1] <= f[2:]))[0] + 1
    mins = []
    for i in idx:
        lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
        res = minimize_scalar(lambda t: float(landscape_value_and_grad(name, t)[0]),
                              bounds=(lo, hi), method="bounded",
                              options={"xatol": 1e-10})
        mins.append(float(res.x))
    mins = np.array(sorted(set(round(m, 8) for m in mins)))
    _MINIMA_CACHE[name] = mins
    return mins.copy()


def domain_contains(name, x, y=None):
    """True when the start point lies inside the landscape domain."""
    if not np.isfinite(x):
        return False
    if not (X_DOMAIN[0] <= x <= X_DOMAIN[1]):
        return False
    if name == "valley":
        if y is None or not np.isfinite(y):
            return False
        return Y_DOMAIN[0] <= y <= Y_DOMAIN[1]
    return True
