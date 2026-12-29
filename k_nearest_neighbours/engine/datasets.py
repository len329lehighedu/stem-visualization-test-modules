"""Built-in simulated layouts for the kNN module."""
import numpy as np

LAYOUTS = ("blobs", "moons")
N_MIN, N_MAX = 10, 300
MOON_JITTER = 0.25
BLOB_SD = 1.0
BLOB_CENTRES = ((-1.0, 0.0), (1.0, 0.0))


def validate_layout(layout):
    """Raise ValueError for an unknown layout name."""
    if layout not in LAYOUTS:
        raise ValueError(f"Unknown layout '{layout}'; choose one of {LAYOUTS}.")


def validate_size(n):
    """Raise ValueError unless n is a positive integer (any sample, incl. the test set)."""
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool):
        raise ValueError("Sample size must be an integer.")
    if n < 1:
        raise ValueError(f"Sample size must be at least 1; got {n}.")


def validate_n(n):
    """Raise ValueError when the training size is out of range (UI limits)."""
    validate_size(n)
    if n < N_MIN or n > N_MAX:
        raise ValueError(f"Training points must be between {N_MIN} and {N_MAX}; got {n}.")


def validate_noise(label_noise):
    """Raise ValueError when the flip probability is out of [0, 0.4]."""
    if not (0.0 <= float(label_noise) <= 0.4):
        raise ValueError(f"Label noise must be in [0, 0.4]; got {label_noise}.")


def make_layout(layout, n, seed, label_noise):
    """Return (features (n,2) float64, labels (n,) int) for a built-in layout.

    Classes are balanced; the odd point goes to class 0. Label flips with
    probability label_noise are applied to the returned labels, so call with
    label_noise=0 for clean test labels.
    """
    validate_layout(layout)
    validate_size(n)
    validate_noise(label_noise)
    rng = np.random.default_rng(seed)
    n0 = (n + 1) // 2
    n1 = n - n0
    if layout == "blobs":
        x0 = rng.normal(loc=BLOB_CENTRES[0], scale=BLOB_SD, size=(n0, 2))
        x1 = rng.normal(loc=BLOB_CENTRES[1], scale=BLOB_SD, size=(n1, 2))
    else:
        t0 = rng.uniform(0.0, np.pi, size=n0)
        t1 = rng.uniform(0.0, np.pi, size=n1)
        x0 = np.column_stack([np.cos(t0), np.sin(t0)])
        x1 = np.column_stack([1.0 - np.cos(t1), 0.5 - np.sin(t1)])
        x0 = x0 + rng.normal(scale=MOON_JITTER, size=x0.shape)
        x1 = x1 + rng.normal(scale=MOON_JITTER, size=x1.shape)
    x = np.vstack([x0, x1]).astype(np.float64)
    y = np.concatenate([np.zeros(n0, dtype=int), np.ones(n1, dtype=int)])
    if label_noise > 0:
        flip = rng.random(n) < label_noise
        y = np.where(flip, 1 - y, y)
    return x, y
