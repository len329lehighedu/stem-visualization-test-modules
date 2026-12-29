"""Simulated two-class 2D datasets, stratified split and standardization."""
import numpy as np
from sklearn.model_selection import train_test_split

DATASETS = ("blobs", "moons", "circles", "spirals")


def _raw(name, noise_sd, n, rng):
    """Generate n points of two classes for the named dataset.

    Noise is scaled per dataset so that 0.0 to 0.6 spans a comparable range.
    """
    half = n // 2
    y = np.concatenate([np.zeros(n - half, int), np.ones(half, int)])
    if name == "blobs":
        centers = np.array([[-1.0, -1.0], [1.0, 1.0]])
        x = centers[y] + rng.normal(0.0, 0.2 + 0.6 * noise_sd, size=(n, 2))
    elif name == "moons":
        t = rng.uniform(0.0, np.pi, size=n)
        x = np.where(y[:, None] == 0,
                     np.column_stack([np.cos(t), np.sin(t)]),
                     np.column_stack([1.0 - np.cos(t), 0.5 - np.sin(t)]))
        x = x + rng.normal(0.0, noise_sd, size=(n, 2))
    elif name == "circles":
        t = rng.uniform(0.0, 2.0 * np.pi, size=n)
        radius = np.where(y == 0, 0.5, 1.0)
        x = np.column_stack([radius * np.cos(t), radius * np.sin(t)])
        x = x + rng.normal(0.0, noise_sd, size=(n, 2))
    else:  # spirals
        r = rng.uniform(0.1, 1.0, size=n)
        t = 1.75 * np.pi * r + np.where(y == 0, 0.0, np.pi)
        x = np.column_stack([r * np.cos(t), r * np.sin(t)])
        x = x + rng.normal(0.0, 0.05 + 0.3 * noise_sd, size=(n, 2))
    return x, y


def make_dataset(name, noise_sd, n_points, train_fraction, seed=42):
    """Generate, split (stratified) and standardize a dataset.

    Standardization uses training-split statistics only, so validation points
    never leak into the scaling. Raises ValueError on invalid inputs.
    """
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Choose one of {', '.join(DATASETS)}.")
    if not 0.0 <= float(noise_sd) <= 0.6:
        raise ValueError("Noise must be between 0.0 and 0.6.")
    if not 40 <= int(n_points) <= 400:
        raise ValueError("Number of points must be between 40 and 400.")
    if not 0.3 <= float(train_fraction) <= 0.8:
        raise ValueError("Training share must be between 0.3 and 0.8.")
    rng = np.random.default_rng(seed)
    x, y = _raw(name, float(noise_sd), int(n_points), rng)
    x_tr, x_va, y_tr, y_va = train_test_split(
        x, y, train_size=float(train_fraction), stratify=y, random_state=seed)
    if len(np.unique(y_tr)) < 2 or len(np.unique(y_va)) < 2:
        raise ValueError("Both classes must appear in both splits; choose another share.")
    mean, sd = x_tr.mean(axis=0), x_tr.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    x_tr = (x_tr - mean) / sd
    x_va = (x_va - mean) / sd
    if not (np.all(np.isfinite(x_tr)) and np.all(np.isfinite(x_va))):
        raise ValueError("Generated data contains non-finite values.")
    return {"x_train": x_tr, "y_train": y_tr.astype(int),
            "x_val": x_va, "y_val": y_va.astype(int),
            "mean": mean, "sd": sd, "name": name}
