"""Random and catalyst-grouped 60/20/20 splits."""
import numpy as np

from engine.check_datafile import NAME


def make_split(df, method, test_fraction, seed):
    """Return index arrays {'train', 'validation', 'test'} for the frame.

    method is 'random' (row-level) or 'by_catalyst' (whole Name groups).
    Validation and test each take test_fraction; the rest is training.
    """
    if method not in ("random", "by_catalyst"):
        raise ValueError(f"Unknown split method: {method}")
    if not 0.05 < test_fraction < 0.4:
        raise ValueError("Test fraction must lie between 0.05 and 0.4.")
    rng = np.random.default_rng(seed)
    n = len(df)
    if method == "random":
        order = rng.permutation(n)
        n_hold = int(round(n * test_fraction))
        test = np.sort(order[:n_hold])
        val = np.sort(order[n_hold:2 * n_hold])
        train = np.sort(order[2 * n_hold:])
        return {"train": train, "validation": val, "test": test}
    groups = df[NAME].astype(str).to_numpy()
    uniq = np.unique(groups)
    if len(uniq) < 3:
        raise ValueError("A split by catalyst needs at least 3 catalysts.")
    order = rng.permutation(len(uniq))
    n_hold = max(1, int(round(len(uniq) * test_fraction)))
    test_g = set(uniq[order[:n_hold]])
    val_g = set(uniq[order[n_hold:2 * n_hold]])
    idx = np.arange(n)
    test = idx[np.isin(groups, list(test_g))]
    val = idx[np.isin(groups, list(val_g))]
    train = idx[~np.isin(groups, list(test_g | val_g))]
    return {"train": train, "validation": val, "test": test}
