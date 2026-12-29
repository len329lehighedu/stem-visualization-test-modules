"""Train/validation split logic per trajectory segment. Pure numpy; never raises into the UI.

Time split keeps the earliest round(train_fraction*n) rows for training, matching the existing
code path. Random sample and random block use a seeded default_rng, so no global RNG state is touched.
"""
import numpy as np

SPLIT_TYPES = ("time", "random_sample", "random_block")
MIN_TRAIN_ROWS = 10
# Fractions outside this band leave too little data on one side to validate or to fit honestly.
FRACTION_MIN = 0.05
FRACTION_MAX = 0.95


def _train_count(n, train_fraction):
    """Target number of training rows, clipped so both sides keep at least one row and the
    existing minimum of 10 training rows is respected when the segment allows it."""
    n_train = int(round(float(train_fraction) * n))
    n_train = min(max(n_train, MIN_TRAIN_ROWS), n - 10)
    return n_train


def split_indices(n, split_type, train_fraction, block_length, seed):
    """Return (train_idx, val_idx) sorted int arrays, disjoint and covering range(n).

    time: earliest rows train, later rows validate (identical to the previous time-split rule).
    random_sample: seeded permutation of single rows picks round(fraction*n) training rows.
    random_block: consecutive blocks of block_length (last may be shorter) are shuffled with the
    seed and added to training until the count reaches the target; the rest validate.
    Raises ValueError with a readable message on invalid input; the UI checks first.
    """
    n = int(n)
    if split_type not in SPLIT_TYPES:
        raise ValueError("unknown split type: %s" % (split_type,))
    if n < 2 * MIN_TRAIN_ROWS:
        raise ValueError("segment has %d rows; at least %d are needed" % (n, 2 * MIN_TRAIN_ROWS))
    n_train = _train_count(n, train_fraction)
    if split_type == "time":
        idx = np.arange(n)
        return idx[:n_train].copy(), idx[n_train:].copy()
    rng = np.random.default_rng(int(seed))
    if split_type == "random_sample":
        perm = rng.permutation(n)
        train = np.sort(perm[:n_train])
        mask = np.zeros(n, dtype=bool)
        mask[train] = True
        return train, np.flatnonzero(~mask)
    # random_block
    L = int(block_length)
    if L < 2 or L > n // 2:
        raise ValueError("block_length must be between 2 and %d for %d rows; got %d" % (n // 2, n, L))
    starts = np.arange(0, n, L)
    order = rng.permutation(len(starts))
    mask = np.zeros(n, dtype=bool)
    count = 0
    for b in order:
        if count >= n_train:
            break
        a = starts[b]
        z = min(a + L, n)
        mask[a:z] = True
        count += z - a
    return np.flatnonzero(mask), np.flatnonzero(~mask)


def training_runs(train_idx):
    """Maximal contiguous (start, stop) runs of sorted training indices."""
    idx = np.asarray(train_idx, dtype=int)
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) != 1)
    starts = np.concatenate(([0], breaks + 1))
    stops = np.concatenate((breaks + 1, [idx.size]))
    return [(int(idx[a]), int(idx[b - 1]) + 1) for a, b in zip(starts, stops)]


def validation_runs(val_idx, min_len=2):
    """Maximal contiguous (start, stop) runs of validation indices with at least min_len points."""
    return [(a, b) for a, b in training_runs(val_idx) if b - a >= min_len]


def check_split_settings(segment_lengths, split_type, train_fraction, block_length, n_terms):
    """Return (ok, message). Never raises; message explains the first problem found."""
    try:
        if split_type not in SPLIT_TYPES:
            return False, "Unknown split type: %s." % (split_type,)
        f = float(train_fraction)
        if not np.isfinite(f) or not (FRACTION_MIN <= f <= FRACTION_MAX):
            return False, ("Train fraction must be between %g and %g; got %g."
                           % (FRACTION_MIN, FRACTION_MAX, f))
        for n in segment_lengths:
            n = int(n)
            if n < 2 * MIN_TRAIN_ROWS:
                return False, "A trajectory has %d rows; at least %d are needed." % (n, 2 * MIN_TRAIN_ROWS)
            n_train = _train_count(n, f)
            if n_train < MIN_TRAIN_ROWS:
                return False, "Only %d training rows; at least %d are needed." % (n_train, MIN_TRAIN_ROWS)
            if n_train < int(n_terms):
                return False, ("Only %d training rows, fewer than the %d library terms; "
                               "raise the train fraction or add data.") % (n_train, int(n_terms))
            if n - n_train < 1:
                return False, "No validation rows remain; lower the train fraction."
            if split_type == "random_block":
                L = block_length
                if not isinstance(L, (int, np.integer)) or isinstance(L, bool):
                    return False, "Block length must be a whole number of samples."
                if L < 2:
                    return False, "Block length must be at least 2 samples."
                if L > n // 2:
                    return False, "Block length %d is too large for a trajectory of %d rows (maximum %d)." % (L, n, n // 2)
        return True, None
    except Exception as exc:
        return False, "Could not check the split settings: " + str(exc)
