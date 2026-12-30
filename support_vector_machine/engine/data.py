"""Seeded generation of the built-in 2D two-class datasets."""
import numpy as np

CLIP = 4.0


def generate(name, noise_sd=1.0, seed=0):
    """Return dict with x (n, 2) and label (n,) in {-1, +1}, clipped to [-4, 4].

    'easy': two blobs at (-2, 0) and (2, 0), sd 0.6 (separable).
    'overlap': blobs at (-1, 0) and (1, 0), sd 1.0.
    'ring': inner disc radius 1 (sd 0.25) vs outer ring radius 2.5 (sd 0.25).
    """
    rng = np.random.default_rng(seed)
    n = 100
    if name == "easy":
        sd = 0.6 * noise_sd
        neg = rng.normal([-2.0, 0.0], sd, size=(n, 2))
        pos = rng.normal([2.0, 0.0], sd, size=(n, 2))
    elif name == "overlap":
        sd = 1.0 * noise_sd
        neg = rng.normal([-1.0, 0.0], sd, size=(n, 2))
        pos = rng.normal([1.0, 0.0], sd, size=(n, 2))
    elif name == "ring":
        sd = 0.25 * noise_sd
        radius_in = rng.normal(1.0, sd, size=n)
        angle_in = rng.uniform(0, 2 * np.pi, size=n)
        neg = np.column_stack([radius_in * np.cos(angle_in), radius_in * np.sin(angle_in)])
        radius_out = rng.normal(2.5, sd, size=n)
        angle_out = rng.uniform(0, 2 * np.pi, size=n)
        pos = np.column_stack([radius_out * np.cos(angle_out), radius_out * np.sin(angle_out)])
    else:
        raise ValueError(f"Unknown dataset '{name}'. Use easy, overlap or ring.")
    x = np.vstack([neg, pos])
    label = np.concatenate([-np.ones(n, dtype=int), np.ones(n, dtype=int)])
    x = np.clip(x, -CLIP, CLIP)
    return {"x": x, "label": label}
