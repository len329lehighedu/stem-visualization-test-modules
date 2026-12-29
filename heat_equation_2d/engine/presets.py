"""Ready-made hot-spot patterns and Gaussian spot builder."""

import numpy as np

PRESETS = {
    "centre": [(0.5, 0.5)],
    "two spots": [(0.3, 0.3), (0.7, 0.7)],
    "ring": [(0.5, 0.25), (0.75, 0.5), (0.5, 0.75), (0.25, 0.5)],
}


def gaussian_spot(N, x, y, radius, amplitude):
    """Gaussian bump on an N x N grid.

    x, y are fractions of the plate side in [0, 1]; radius is a fraction of the side.
    """
    if radius <= 0:
        raise ValueError("spot radius must be positive")
    xs = np.linspace(0.0, 1.0, N)
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    d2 = (X - x) ** 2 + (Y - y) ** 2
    return amplitude * np.exp(-d2 / (2.0 * radius * radius))


def add_spot(field, x, y, radius, amplitude):
    """Return the field with one Gaussian spot added."""
    N = field.shape[0]
    return field + gaussian_spot(N, x, y, radius, amplitude)
