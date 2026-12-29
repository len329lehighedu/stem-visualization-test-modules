"""Two interleaved moons with label noise, plus evaluation grids and a hand-made dataset."""
import numpy as np
import pandas as pd

JITTER = 0.2
TEST_SIZE = 1000
TRAIN_SEED_BASE = 1000
TEST_SEED_BASE = 5_000


def _moons_clean(n_points, rng):
    """Noiseless moons with balanced classes and Gaussian jitter."""
    n_half = n_points // 2
    n_other = n_points - n_half
    t0 = rng.uniform(0.0, np.pi, n_half)
    t1 = rng.uniform(0.0, np.pi, n_other)
    x0 = np.column_stack([np.cos(t0), np.sin(t0)])
    x1 = np.column_stack([1.0 - np.cos(t1), 0.5 - np.sin(t1)])
    x = np.vstack([x0, x1]) + rng.normal(0.0, JITTER, size=(n_points, 2))
    labels = np.concatenate([np.zeros(n_half, dtype=int), np.ones(n_other, dtype=int)])
    return x, labels


def _flip(labels, label_noise, rng):
    """Flip each label independently with probability label_noise."""
    if not 0.0 <= label_noise <= 0.4:
        raise ValueError("label_noise must be between 0.0 and 0.4")
    flips = rng.uniform(size=labels.shape[0]) < label_noise
    return np.where(flips, 1 - labels, labels)


def _frame(x, labels):
    """Pack coordinates and labels into the fixed column order."""
    return pd.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "label": labels.astype(int)})


def make_train(n_points, label_noise, draw_index):
    """Training set of n_points rows; seed derived from draw_index.

    Columns are x1, x2, label. Reproducible for the same arguments.
    """
    if not 30 <= int(n_points) <= 500:
        raise ValueError("n_points must be between 30 and 500")
    rng = np.random.default_rng(TRAIN_SEED_BASE + int(draw_index))
    x, labels = _moons_clean(int(n_points), rng)
    return _frame(x, _flip(labels, float(label_noise), rng))


def make_test(label_noise, draw_index):
    """Fresh 1000-point test set from the same generator, with a separate seed."""
    rng = np.random.default_rng(TEST_SEED_BASE + int(draw_index))
    x, labels = _moons_clean(TEST_SIZE, rng)
    return _frame(x, _flip(labels, float(label_noise), rng))


def grid(size, df):
    """Meshgrid over the data range plus a 0.5 margin.

    Returns (xx, yy, points) where points is an (size*size, 2) array.
    """
    x_min, x_max = df["x1"].min() - 0.5, df["x1"].max() + 0.5
    y_min, y_max = df["x2"].min() - 0.5, df["x2"].max() + 0.5
    xs = np.linspace(x_min, x_max, int(size))
    ys = np.linspace(y_min, y_max, int(size))
    xx, yy = np.meshgrid(xs, ys)
    points = np.column_stack([xx.ravel(), yy.ravel()])
    return xx, yy, points


def hand_dataset():
    """Hand-built 8-point 1D-in-2D dataset with a clear best Gini threshold.

    Feature x1 carries the signal; x2 is constant zero so only x1 can split.
    Classes are 0 on the left (x1 in 1..4) and 1 on the right (x1 in 6..9).
    """
    x1 = np.array([1.0, 2.0, 3.0, 4.0, 6.0, 7.0, 8.0, 9.0])
    x2 = np.zeros(8)
    label = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    return pd.DataFrame({"x1": x1, "x2": x2, "label": label})
