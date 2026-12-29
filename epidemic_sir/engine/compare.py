"""Pinned-run comparison helpers."""
import numpy as np


def pair_curves(pinned, new):
    """Return aligned day and infected arrays for a pinned and a new timeline.

    Each timeline has times and counts['I']. The day axis is the longer of the
    two; the shorter series is padded with its last value (the outbreak is over).
    """
    t_p = np.asarray(pinned["times"], dtype=float)
    t_n = np.asarray(new["times"], dtype=float)
    i_p = np.asarray(pinned["counts"]["I"], dtype=float)
    i_n = np.asarray(new["counts"]["I"], dtype=float)
    length = max(len(t_p), len(t_n))
    day = np.linspace(0.0, max(t_p[-1], t_n[-1]), length)
    ip = np.interp(day, t_p, i_p)
    inn = np.interp(day, t_n, i_n)
    return {"day": day, "pinned_infected": ip, "new_infected": inn}
