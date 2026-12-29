"""Vaccination coverage sweep for the herd immunity experiment (F6)."""
import numpy as np

from engine.simulate import run_outbreak

TAKEOFF_FRACTION = 0.10


def coverage_sweep(r0, n=1000, coverages=None, runs=8, seed_base=1):
    """Share of runs in which the outbreak took off at each coverage.

    A take-off run has attack above 10% of N. Returns coverage list,
    take-off shares and the threshold 1 - 1/R0 (as a percentage).
    """
    if coverages is None:
        coverages = list(range(0, 101, 10))
    rates = []
    for cov in coverages:
        hits = 0
        for k in range(runs):
            params = {
                "r0": r0, "infectious_days": 5.0, "vaccination_pct": float(cov),
                "isolation_pct": 0.0, "isolation_delay_days": 0.0, "beds": 60,
                "town_type": "simple", "seed": seed_base + k,
            }
            tl = run_outbreak(params, n=n, days=120)
            total_inf = int(np.sum(tl["person"]["state"] != "S") - np.sum(tl["person"]["state"] == "V"))
            hits += int(total_inf > TAKEOFF_FRACTION * n)
        rates.append(hits / runs)
    threshold = 100.0 * (1.0 - 1.0 / r0) if r0 > 1 else 0.0
    return {"coverage": list(coverages), "takeoff_share": rates, "threshold_pct": threshold}
