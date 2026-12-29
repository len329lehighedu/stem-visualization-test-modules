"""Validation and clipping of user settings with visible messages."""
import math

from engine.landscapes import X_DOMAIN, Y_DOMAIN, domain_contains

LR_RANGE_1D = (0.001, 1.5)
LR_RANGE_VALLEY = (0.001, 0.12)
BETA_RANGE = (0.0, 0.99)


def validate_settings(lr, beta, start, name):
    """Clip lr, beta and start into range and list a message for each clip.

    start is x for 1D or (x, y) for the valley. A non-finite or out-of-domain
    start is rejected: the returned start is None and the caller keeps the
    previous start. Returns (settings dict, messages list).
    """
    messages = []
    lo, hi = LR_RANGE_VALLEY if name == "valley" else LR_RANGE_1D
    lr = float(lr)
    if not math.isfinite(lr):
        messages.append("Learning rate is not a number; using 0.1.")
        lr = 0.1
    elif lr < lo or lr > hi:
        clipped = min(max(lr, lo), hi)
        messages.append(f"Learning rate {lr:g} is out of range; clipped to {clipped:g}.")
        lr = clipped

    beta = float(beta)
    if not math.isfinite(beta):
        messages.append("Momentum is not a number; using 0.")
        beta = 0.0
    elif beta < BETA_RANGE[0] or beta > BETA_RANGE[1]:
        clipped = min(max(beta, BETA_RANGE[0]), BETA_RANGE[1])
        messages.append(f"Momentum {beta:g} is out of range; clipped to {clipped:g}.")
        beta = clipped

    if name == "valley":
        x, y = start
    else:
        x, y = start, None
    ok = domain_contains(name, float(x), None if y is None else float(y))
    if not ok:
        messages.append(
            f"Start point ({x}, {y}) is outside the domain x in {list(X_DOMAIN)}"
            + (f", y in {list(Y_DOMAIN)}" if name == "valley" else "")
            + "; the previous start is kept.")
        start_out = None
    else:
        start_out = (float(x), float(y)) if name == "valley" else float(x)
    return {"lr": lr, "beta": beta, "start": start_out, "name": name}, messages
