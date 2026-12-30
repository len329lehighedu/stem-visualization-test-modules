"""Illustrative lift z = x1^2 + x2^2 for the ring view; not the RBF feature map."""
import numpy as np


def lift_ring(x1, x2):
    """Return z = x1^2 + x2^2 as a numpy array."""
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    return x1 ** 2 + x2 ** 2
