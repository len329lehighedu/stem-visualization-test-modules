"""Validation of control values; raises ValueError with a readable message."""

LIMITS = {
    "n_hidden": (1, 30, int),
    "noise_sd": (0.0, 0.6, float),
    "n_points": (40, 400, int),
    "train_fraction": (0.3, 0.8, float),
    "learning_rate": (0.01, 1.0, float),
    "max_epochs": (100, 3000, int),
}

# The names a learner reads in the Train tab, so messages match the sliders.
LABELS = {
    "n_hidden": "Hidden neurons",
    "noise_sd": "Noise",
    "n_points": "Number of points",
    "train_fraction": "Training share",
    "learning_rate": "Learning rate",
    "max_epochs": "Max epochs",
}


def check_controls(**values):
    """Check each numeric control against its range; return the validated values."""
    out = {}
    for name, raw in values.items():
        if name not in LIMITS:
            out[name] = raw
            continue
        lo, hi, kind = LIMITS[name]
        label = LABELS[name]
        try:
            v = kind(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{label} must be a number.")
        if not lo <= v <= hi:
            raise ValueError(f"{label} must be between {lo} and {hi}; got {v}.")
        out[name] = v
    return out
