"""Bootstrap Ensemble SINDy: resample whole training segments, refit STLSQ, aggregate.

Derivatives and library rows are precomputed per segment by the caller, so each member only
indexes stacked rows and runs the existing STLSQ. Member seeds come from a SeedSequence
separate from the single-fit draws, so off-mode numbers are unaffected.
"""
import numpy as np

from engine.stlsq import stlsq

SIZE_MIN = 5
SIZE_MAX = 100
MIN_SEGMENTS = 4


def member_seeds(base_seed, size):
    """Return `size` integer child seeds spawned from SeedSequence(base_seed).

    The spawn is separate from the single-fit random draws, so off-mode results are unchanged.
    """
    ss = np.random.SeedSequence(int(base_seed))
    return [int(c.generate_state(1, dtype=np.uint32)[0]) for c in ss.spawn(int(size))]


def member_rows(segments, rng, min_rows, block_fraction=0.05):
    """Draw one bootstrap member from training segments.

    segments: list of (Theta, dX) pairs, one per training run, already computed per segment.
    With at least MIN_SEGMENTS segments, whole segments are drawn with replacement.
    Otherwise each segment is split into contiguous blocks of about block_fraction of its
    rows and blocks are drawn with replacement; a block never crosses a segment boundary.
    Returns stacked (Theta, dX).
    """
    Th_list, dX_list = [], []
    if len(segments) >= MIN_SEGMENTS:
        idx = rng.integers(0, len(segments), size=len(segments))
        for i in idx:
            Th_list.append(segments[i][0])
            dX_list.append(segments[i][1])
    else:
        blocks = []
        for s, (Th, dX) in enumerate(segments):
            m = Th.shape[0]
            L = max(1, int(round(block_fraction * m)))
            starts = np.arange(0, max(1, m - L + 1), L)
            for st in starts:
                blocks.append((s, int(st), int(min(st + L, m))))
        if not blocks:
            raise ValueError("no blocks available for resampling")
        pick = rng.integers(0, len(blocks), size=len(blocks))
        for b in pick:
            s, a, z = blocks[b]
            Th_list.append(segments[s][0][a:z])
            dX_list.append(segments[s][1][a:z])
    Theta = np.vstack(Th_list)
    dX = np.vstack(dX_list)
    if Theta.shape[0] < min_rows:
        raise ValueError("member has %d rows, below the minimum of %d" % (Theta.shape[0], min_rows))
    return Theta, dX


def fit_ensemble(segments, library_names, threshold, ridge, size, seed, min_rows,
                 block_fraction=0.05, cutoff=0.6):
    """Fit B bootstrap members and aggregate them.

    segments: list of (Theta, dX) per training segment (Theta columns follow library_names).
    Returns a dict with inclusion (p, n), median_coef, mean_coef, p05_coef, p95_coef, std_coef (p, n),
    n_valid, n_size, single_segment (bool), warning (str or None), robust (p, n) bool.
    Raises ValueError with a readable message if size is outside 5 to 100 or n_valid is 0.
    """
    size = int(size)
    if size < SIZE_MIN or size > SIZE_MAX:
        raise ValueError("ensemble size must be between %d and %d; got %d" % (SIZE_MIN, SIZE_MAX, size))
    if not segments:
        raise ValueError("no training segments are available for the ensemble")
    seeds = member_seeds(seed, size)
    coefs = []
    for s in seeds:
        rng = np.random.default_rng(s)
        try:
            Theta, dX = member_rows(segments, rng, min_rows, block_fraction)
            Xi, _ = stlsq(Theta, dX, threshold, ridge)
        except ValueError:
            continue
        if not np.all(np.isfinite(Xi)):
            continue
        coefs.append(Xi)
    n_valid = len(coefs)
    if n_valid == 0:
        raise ValueError("no valid ensemble member: every resample was too small or unstable; "
                         "increase the data or lower the threshold")
    C = np.stack(coefs, axis=0)
    inclusion = np.mean(C != 0.0, axis=0)
    median_coef = np.median(C, axis=0)
    mean_coef = np.mean(C, axis=0)
    p05 = np.percentile(C, 5, axis=0)
    p95 = np.percentile(C, 95, axis=0)
    std = np.std(C, axis=0)
    single = len(segments) < MIN_SEGMENTS
    warning = None
    if single:
        warning = ("Fewer than %d segments: ensemble uses contiguous block resampling and is "
                   "weaker than multi-trajectory data." % MIN_SEGMENTS)
    return dict(inclusion=inclusion, median_coef=median_coef, mean_coef=mean_coef, p05_coef=p05, p95_coef=p95,
                std_coef=std, n_valid=n_valid, n_size=size, single_segment=single,
                warning=warning, robust=inclusion >= float(cutoff), cutoff=float(cutoff))
