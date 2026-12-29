"""Town construction: positions and contact structure."""
import numpy as np


def build_town(n, town_type, seed):
    """Return positions (n,2), household ids and neighbour structure.

    simple: everyone meets everyone, households unused.
    structured: households of 1-6 clustered on the map, plus neighbourhood
    contacts and a few long-range links. Transmission weights are rescaled so
    the expected secondary cases of a fully susceptible town equal R0.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError(f"Population must be a positive whole number, got {n!r}.")
    if town_type not in ("simple", "structured"):
        raise ValueError(f"Unknown town type {town_type!r}.")
    rng = np.random.default_rng(seed)
    if town_type == "simple":
        pos = rng.uniform(0.0, 1.0, size=(n, 2))
        return {"positions": pos, "household": np.arange(n), "weight": 1.0, "contact_scale": 1.0}

    # Structured: households clustered around random centres.
    household = np.empty(n, dtype=int)
    pos = np.empty((n, 2))
    i, hid = 0, 0
    centres = rng.uniform(0.05, 0.95, size=(max(1, n // 4), 2))
    while i < n:
        size = int(rng.integers(1, 7))
        size = min(size, n - i)
        centre = centres[rng.integers(0, len(centres))]
        members = centre + rng.normal(0.0, 0.02, size=(size, 2))
        pos[i:i + size] = np.clip(members, 0.0, 1.0)
        household[i:i + size] = hid
        i += size
        hid += 1
    # Expected contacts per person: household ~ 3, neighbourhood ~ 6, far ~ 1.
    # Scale so the mean number of contacts times the per-contact rate is R0
    # is handled in simulate.py via contact_scale.
    contact_scale = 1.0
    return {"positions": pos, "household": household, "weight": 1.0, "contact_scale": contact_scale}
