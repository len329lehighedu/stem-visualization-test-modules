"""Town graph: people as points, contacts as edges. Built once per process."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

from engine.settings import N_PEOPLE

K_NEAREST = 6
LONG_RANGE_FRACTION = 0.25
RANDOM_MIXING_DEGREE = 8.0


@dataclass(frozen=True)
class Town:
    """Fixed population layout and contact network."""
    positions: np.ndarray
    edges: np.ndarray
    mean_degree: float
    excess_degree: float


def _excess_degree(n, edges):
    """Mean excess degree q = (<k^2> - <k>) / <k> from the edge list."""
    deg = np.bincount(edges.ravel(), minlength=n).astype(float)
    mean_k = deg.mean()
    mean_k2 = (deg ** 2).mean()
    return float((mean_k2 - mean_k) / mean_k) if mean_k > 0 else 0.0


def _spatial(seed):
    """Nearest-neighbour graph plus random long-range links."""
    rng = np.random.default_rng(seed)
    pos = rng.random((N_PEOPLE, 2))
    _, idx = cKDTree(pos).query(pos, k=K_NEAREST + 1)
    pairs = set()
    for i in range(N_PEOPLE):
        for j in idx[i, 1:]:
            a, b = (i, int(j)) if i < j else (int(j), i)
            pairs.add((a, b))
    n_long = int(LONG_RANGE_FRACTION * len(pairs))
    while n_long > 0:
        a, b = rng.integers(0, N_PEOPLE, size=2)
        if a == b:
            continue
        a, b = (int(a), int(b)) if a < b else (int(b), int(a))
        if (a, b) not in pairs:
            pairs.add((a, b))
            n_long -= 1
    edges = np.array(sorted(pairs), dtype=np.int64)
    return pos, edges


def _random_mixing(seed):
    """Configuration-model graph with Poisson degrees (mean degree 8), no positions."""
    rng = np.random.default_rng(seed)
    while True:
        deg = rng.poisson(RANDOM_MIXING_DEGREE, size=N_PEOPLE)
        if deg.sum() % 2 == 0:
            break
    stubs = np.repeat(np.arange(N_PEOPLE), deg)
    rng.shuffle(stubs)
    pairs = stubs.reshape(-1, 2)
    keep = pairs[:, 0] != pairs[:, 1]
    pairs = np.sort(pairs[keep], axis=1)
    pairs = np.unique(pairs, axis=0)
    pos = rng.random((N_PEOPLE, 2))
    return pos, pairs.astype(np.int64)


@lru_cache(maxsize=8)
def build_town(seed=7, mode="spatial"):
    """Return the cached Town for (seed, mode). mode is 'spatial' or 'random_mixing'."""
    if mode == "spatial":
        pos, edges = _spatial(seed)
    elif mode == "random_mixing":
        pos, edges = _random_mixing(seed)
    else:
        raise ValueError("mode must be 'spatial' or 'random_mixing'")
    deg = np.bincount(edges.ravel(), minlength=N_PEOPLE).astype(float)
    return Town(positions=pos, edges=edges, mean_degree=float(deg.mean()),
                excess_degree=_excess_degree(N_PEOPLE, edges))
