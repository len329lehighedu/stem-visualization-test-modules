"""Simulates the built-in loan applicant set with a known logistic truth."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq

N = 2000
TRUE_WEIGHTS = np.array([-0.8, 1.0, -0.5])  # income, debt ratio, years, per SD
TARGET_PREVALENCE = 0.10
PREVALENCE_BAND = (0.09, 0.11)
MAX_REDRAWS = 20


def _draw_raw(rng, n):
    """Raw applicant inputs in their natural units."""
    income = np.clip(rng.lognormal(mean=np.log(55.0), sigma=0.45, size=n), 15.0, 200.0)
    debt = 0.05 + 0.90 * rng.beta(2.0, 5.0, size=n)
    years = np.clip(rng.gamma(shape=1.5, scale=4.0, size=n), 0.0, 40.0)
    return income, debt, years


def _intercept_for_prevalence(z, target):
    """Solve the intercept so the mean default probability equals the target."""
    lin = z @ TRUE_WEIGHTS
    f = lambda b0: np.mean(1.0 / (1.0 + np.exp(-(b0 + lin)))) - target
    return brentq(f, -10.0, 10.0)


def build_applicants(seed=42):
    """Return (frame, means, sds, seed_used) for the built-in data.

    The seed is fixed (42 by default); if the realised default rate falls
    outside 9-11% the next fixed seed is used, so the result is reproducible.
    """
    for k in range(MAX_REDRAWS):
        s = seed + k
        rng = np.random.default_rng(s)
        income, debt, years = _draw_raw(rng, N)
        raw = np.column_stack([income, debt, years])
        means = raw.mean(axis=0)
        sds = raw.std(axis=0, ddof=0)
        z = (raw - means) / sds
        b0 = _intercept_for_prevalence(z, TARGET_PREVALENCE)
        p = 1.0 / (1.0 + np.exp(-(b0 + z @ TRUE_WEIGHTS)))
        y = (rng.uniform(size=N) < p).astype(int)
        rate = y.mean()
        if PREVALENCE_BAND[0] <= rate <= PREVALENCE_BAND[1]:
            frame = pd.DataFrame({
                "income_k": income,
                "debt_ratio": debt,
                "years_employed": years,
                "defaulted": y,
            })
            stats = {"means": means, "sds": sds}
            return frame, means, sds, s
    raise RuntimeError("Could not draw a data set with default rate in 9-11%.")


def standardise(frame, means, sds):
    """Z-score the three inputs with the stored means and sds."""
    raw = frame[["income_k", "debt_ratio", "years_employed"]].to_numpy(dtype=float)
    return (raw - means) / sds


def draw_large_sample(seed, n):
    """Draw a large sample with the same truth for coefficient recovery."""
    rng = np.random.default_rng(seed)
    income, debt, years = _draw_raw(rng, n)
    raw = np.column_stack([income, debt, years])
    means = raw.mean(axis=0)
    sds = raw.std(axis=0, ddof=0)
    z = (raw - means) / sds
    b0 = _intercept_for_prevalence(z, TARGET_PREVALENCE)
    p = 1.0 / (1.0 + np.exp(-(b0 + z @ TRUE_WEIGHTS)))
    y = (rng.uniform(size=n) < p).astype(int)
    return z, y
