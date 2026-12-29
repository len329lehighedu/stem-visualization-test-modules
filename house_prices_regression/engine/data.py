"""Synthetic house data generator and CSV writer."""

import io

import numpy as np
import pandas as pd

COLUMNS = [
    "sqft", "bedrooms", "bathrooms", "age_years", "lot_sqft",
    "dist_center_miles", "noise1", "noise2", "noise3", "price_usd",
]
REAL_FEATURES = ["sqft", "bedrooms", "bathrooms", "age_years", "lot_sqft", "dist_center_miles"]
NOISE_FEATURES = ["noise1", "noise2", "noise3"]
ALL_FEATURES = REAL_FEATURES + NOISE_FEATURES
TRUE_COEF = {
    "sqft": 110.0,
    "bedrooms": 6000.0,
    "bathrooms": 9000.0,
    "age_years": -800.0,
    "lot_sqft": 0.8,
    "dist_center_miles": -5000.0,
    "noise1": 0.0,
    "noise2": 0.0,
    "noise3": 0.0,
}
# The intercept is raised so that no generated price is negative: the worst
# case of the other terms (small, old, far houses) is about -107000 dollars,
# and the validator rejects prices <= 0. Slopes are unaffected.
TRUE_INTERCEPT = 150000.0


def generate_houses(n: int = 50, seed: int = 0, noise_sd: float = 20000.0,
                    outliers: bool = True) -> pd.DataFrame:
    """Generate synthetic houses following the data contract.

    With outliers=True, three prices are shifted by about 100000 dollars and
    one house is a mansion near 6500 sqft (placed at index 0).
    """
    rng = np.random.default_rng(seed)
    sqft = rng.uniform(600.0, 3500.0, size=n)
    bedrooms = np.clip(np.round(sqft / 700.0 + rng.normal(0, 0.5, n)), 1, 7)
    bathrooms = np.clip(np.round(sqft / 1000.0 + rng.normal(0, 0.4, n)), 1, 5)
    age = rng.uniform(0.0, 80.0, size=n)
    lot = rng.uniform(1000.0, 20000.0, size=n)
    dist = rng.uniform(0.5, 25.0, size=n)
    noise1 = rng.normal(0, 1, n)
    noise2 = rng.normal(0, 1, n)
    noise3 = rng.normal(0, 1, n)
    if outliers:
        sqft[0] = 6500.0
        bedrooms[0] = 7.0
        bathrooms[0] = 5.0
    eps = rng.normal(0, noise_sd, n) if noise_sd > 0 else np.zeros(n)
    price = (TRUE_INTERCEPT + 110.0 * sqft + 6000.0 * bedrooms + 9000.0 * bathrooms
             - 800.0 * age + 0.8 * lot - 5000.0 * dist + eps)
    if outliers:
        shift_idx = [0, 1, 2]
        signs = np.array([1.0, -1.0, 1.0])
        price[shift_idx] += signs * 100000.0
    df = pd.DataFrame({
        "sqft": sqft, "bedrooms": bedrooms, "bathrooms": bathrooms,
        "age_years": age, "lot_sqft": lot, "dist_center_miles": dist,
        "noise1": noise1, "noise2": noise2, "noise3": noise3,
        "price_usd": price,
    })
    return df[COLUMNS].astype("float64")


def builtin_houses() -> pd.DataFrame:
    """Built-in sample: seed 0, n=50, with outliers."""
    return generate_houses(n=50, seed=0, noise_sd=20000.0, outliers=True)


def noise_free_houses() -> pd.DataFrame:
    """Noise-free variant (sd 0, n=200) used to check coefficient recovery."""
    return generate_houses(n=200, seed=0, noise_sd=0.0, outliers=False)


def seeded_houses(seed: int) -> pd.DataFrame:
    """Generator for seeds 0-19 used in rate-based checks."""
    return generate_houses(n=50, seed=seed, noise_sd=20000.0, outliers=True)


def to_csv_text(df: pd.DataFrame) -> str:
    """Write a DataFrame to CSV with 17 significant digits (exact float round trip).

    %r is not used: on NumPy 2 it writes "np.float64(...)", which is not a number.
    """
    buf = io.StringIO()
    df[COLUMNS].to_csv(buf, index=False, float_format="%.17g")
    return buf.getvalue()
