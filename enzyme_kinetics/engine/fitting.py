"""Direct nonlinear least squares and Lineweaver-Burk fitting."""
import numpy as np
from scipy.optimize import least_squares

from engine.model import michaelis_menten


def _residuals(log_params, S, v):
    vmax, km = np.exp(log_params)
    return michaelis_menten(S, vmax, km) - v


def fit_direct(S, v, seeds_rng=None):
    """Fit Vmax and Km by nonlinear least squares on v versus S.

    Uses log parameters so both stay positive, three starts, and keeps the
    lowest-cost result. seeds_rng perturbs the extra starts when given.
    """
    S = np.asarray(S, dtype=float)
    v = np.asarray(v, dtype=float)
    if S.size < 2 or np.any(S <= 0):
        raise ValueError("Direct fit needs at least two positive substrate values.")
    vmax0 = 1.2 * max(float(np.max(v)), 1e-9)
    km0 = float(np.median(S))
    starts = [(vmax0, km0)]
    if seeds_rng is None:
        starts.append((vmax0 * 0.8, km0 * 0.5))
        starts.append((vmax0 * 1.5, km0 * 2.0))
    else:
        for _ in range(2):
            starts.append((vmax0 * np.exp(seeds_rng.normal(0, 0.3)),
                           km0 * np.exp(seeds_rng.normal(0, 0.3))))
    best = None
    for vs, ks in starts:
        x0 = np.log([max(vs, 1e-9), max(ks, 1e-9)])
        res = least_squares(_residuals, x0, args=(S, v), diff_step=1e-4,
                            method="trf")
        if best is None or res.cost < best.cost:
            best = res
    vmax, km = np.exp(best.x)
    return {"vmax": float(vmax), "km": float(km), "cost": float(best.cost),
            "converged": bool(best.success)}


def reciprocal_points(S, v):
    """Return 1/S and 1/v for measurements with v > 0, and the number dropped.

    Points with v <= 0 cannot be inverted, so they are excluded and counted
    rather than turned into inf or NaN.
    """
    S = np.asarray(S, dtype=float)
    v = np.asarray(v, dtype=float)
    keep = v > 0
    return {"x": 1.0 / S[keep], "y": 1.0 / v[keep],
            "n_dropped": int(np.sum(~keep))}


def fit_lineweaver_burk(S, v):
    """Fit the Lineweaver-Burk line 1/v = slope/S + intercept by unweighted polyfit.

    Vmax = 1/intercept and Km = slope/intercept. A non-positive intercept or
    slope gives status 'invalid' rather than a meaningless estimate.
    """
    pts = reciprocal_points(S, v)
    n_used = pts["x"].size
    if n_used < 2:
        return {"vmax": float("nan"), "km": float("nan"), "status": "invalid",
                "n_dropped": pts["n_dropped"], "n_used": n_used}
    slope, intercept = np.polyfit(pts["x"], pts["y"], 1)
    if intercept <= 0 or slope <= 0:
        return {"vmax": float("nan"), "km": float("nan"), "status": "invalid",
                "n_dropped": pts["n_dropped"], "n_used": n_used,
                "slope": float(slope), "intercept": float(intercept)}
    return {"vmax": float(1.0 / intercept), "km": float(slope / intercept),
            "status": "valid", "n_dropped": pts["n_dropped"], "n_used": n_used,
            "slope": float(slope), "intercept": float(intercept)}
