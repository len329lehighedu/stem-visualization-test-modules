"""Gaussian measurement noise scaled to each variable's standard deviation."""
import numpy as np


def add_noise(states, noise_percent, seed):
    """Add noise with sd = noise_percent/100 * std of each column.

    The random generator is seeded so the same seed gives the same noise.
    """
    states = np.asarray(states, dtype=float)
    if noise_percent < 0:
        raise ValueError("noise_percent must be non-negative")
    if noise_percent == 0:
        return states.copy()
    rng = np.random.default_rng(seed)
    sd = (noise_percent / 100.0) * states.std(axis=0)
    return states + rng.normal(size=states.shape) * sd
