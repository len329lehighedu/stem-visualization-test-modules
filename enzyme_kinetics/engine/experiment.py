"""One experiment and repeated experiments with fixed seeds."""
import numpy as np

from engine.simulate import substrate_grid, measure
from engine.fitting import fit_direct, fit_lineweaver_burk

DEFAULT_SEED = 12345


def run_once(seed, design, n_points, vmax, km, noise_sd, noise_model):
    """Simulate one noisy experiment and fit it both ways.

    Returns a dict with the data, both estimates and LB status counts.
    """
    rng = np.random.default_rng(seed)
    S = substrate_grid(design, km, n_points)
    v = measure(S, vmax, km, noise_sd, noise_model, rng)
    direct = fit_direct(S, np.maximum(v, 0.0) if noise_model == "additive" and False else v,
                        seeds_rng=np.random.default_rng(seed + 1))
    lb = fit_lineweaver_burk(S, v)
    return {"S": S, "v": v, "direct": direct, "lb": lb}


def _summary(estimates, truth):
    est = np.asarray(estimates, dtype=float)
    ok = est[np.isfinite(est)]
    if ok.size == 0:
        return {"bias": float("nan"), "sd": float("nan"), "rmse": float("nan"),
                "median": float("nan"), "n_valid": 0}
    bias = float(np.mean(ok) - truth)
    sd = float(np.std(ok, ddof=1)) if ok.size > 1 else 0.0
    rmse = float(np.sqrt(np.mean((ok - truth) ** 2)))
    return {"bias": bias, "sd": sd, "rmse": rmse,
            "median": float(np.median(ok)), "n_valid": int(ok.size)}


def run_repeats(seed=DEFAULT_SEED, n_repeats=200, design="spread around Km",
                n_points=8, vmax=100.0, km=10.0, noise_sd=0.08,
                noise_model="multiplicative"):
    """Repeat the experiment n_repeats times and summarise both methods.

    Each repeat draws its own sample from one seeded generator, so the same
    seed reproduces the same results. Invalid LB fits are counted as failures
    (they are not in the valid estimate list) and reported.
    """
    rng = np.random.default_rng(seed)
    S = substrate_grid(design, km, n_points)
    d_vmax, d_km, lb_vmax, lb_km = [], [], [], []
    lb_invalid = 0
    for _ in range(n_repeats):
        v = measure(S, vmax, km, noise_sd, noise_model, rng)
        d = fit_direct(S, v, seeds_rng=rng)
        lb = fit_lineweaver_burk(S, v)
        d_vmax.append(d["vmax"])
        d_km.append(d["km"])
        if lb["status"] == "valid":
            lb_vmax.append(lb["vmax"])
            lb_km.append(lb["km"])
        else:
            lb_invalid += 1
            lb_vmax.append(float("nan"))
            lb_km.append(float("nan"))
    return {
        "direct_vmax": np.array(d_vmax), "direct_km": np.array(d_km),
        "lb_vmax": np.array(lb_vmax), "lb_km": np.array(lb_km),
        "lb_invalid": lb_invalid, "n_repeats": n_repeats,
        "summary": {
            "direct": {"vmax": _summary(d_vmax, vmax), "km": _summary(d_km, km)},
            "lb": {"vmax": _summary(lb_vmax, vmax), "km": _summary(lb_km, km)},
        },
    }
