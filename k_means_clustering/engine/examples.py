"""Seeded generators for the built-in example datasets."""
import numpy as np
import pandas as pd

EXAMPLE_NAMES = ["blobs", "unequal_scales", "overlapping", "uniform", "real_like"]


def make_example(name: str, seed: int = 42) -> pd.DataFrame:
    """Return a DataFrame with x, y, group columns for a named example."""
    rng = np.random.default_rng(seed)
    if name == "blobs":
        centers = np.array([[0.0, 0.0], [8.0, 0.0], [4.0, 7.0]])
        labels = np.repeat(np.arange(3), 50)
        pts = centers[labels] + rng.normal(0, 0.5, size=(150, 2))
        return pd.DataFrame({"x": pts[:, 0], "y": pts[:, 1], "group": [f"g{i + 1}" for i in labels]})
    if name == "unequal_scales":
        labels = np.repeat(np.arange(3), 50)
        # g1, g2 differ only in y (small scale); g3 sits far away in x (large scale).
        # Raw distance is dominated by x, so raw k-means merges g1 and g2.
        x = np.where(labels == 2, 600.0, 0.0) + rng.normal(0, 300.0, size=150)
        y = labels * 8.0 + rng.normal(0, 0.5, size=150)
        return pd.DataFrame({"x": x, "y": y, "group": [f"g{i + 1}" for i in labels]})
    if name == "overlapping":
        labels = np.repeat(np.arange(2), 100)
        centers = np.array([[0.0, 0.0], [3.0, 0.0]])
        pts = centers[labels] + rng.normal(0, 1.0, size=(200, 2))
        return pd.DataFrame({"x": pts[:, 0], "y": pts[:, 1], "group": [f"g{i + 1}" for i in labels]})
    if name == "uniform":
        pts = rng.uniform(0, 10, size=(200, 2))
        return pd.DataFrame({"x": pts[:, 0], "y": pts[:, 1], "group": "none"})
    if name == "real_like":
        n = 120
        labels = rng.integers(0, 3, size=n)
        centers = np.array([[10.0, 50.0], [20.0, 80.0], [30.0, 40.0]])
        pts = centers[labels] + rng.normal(0, 4.0, size=(n, 2))
        x = pts[:, 0].copy()
        y = pts[:, 1].copy()
        x[rng.choice(n, 8, replace=False)] = np.nan
        y[rng.choice(n, 6, replace=False)] = np.nan
        cats = np.array(["north", "south", "east"])
        return pd.DataFrame({"x": x, "y": y, "region": cats[labels], "group": [f"g{i + 1}" for i in labels]})
    raise ValueError(f"Unknown example dataset: {name}")
