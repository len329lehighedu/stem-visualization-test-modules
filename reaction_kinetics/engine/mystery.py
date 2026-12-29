"""Seeded hidden kinetics dataset for practice.

The hidden order, k, A0 and noise level are drawn from a numpy Generator.
The answer is returned in a separate key that the UI must not display
before the learner reveals it.
"""
from __future__ import annotations

import numpy as np

from engine.kinetics import rate_curve, add_noise, span_end

MAX_MYSTERY_NOISE = 0.03


def make_mystery(seed):
    """Build a hidden dataset from an integer seed.

    Returns 't', 'A' (noisy), and 'hidden' with the order, k, A0 and noise sd.
    """
    seed = int(seed)
    if seed < 1:
        raise ValueError("mystery seed must be an integer from 1 to 50")
    rng = np.random.default_rng(seed)
    order = int(rng.integers(0, 3))
    a0 = float(rng.choice([0.5, 1.0, 1.5]))
    k_choices = {0: [0.01, 0.02], 1: [0.04, 0.06], 2: [0.04, 0.06]}
    k = float(rng.choice(k_choices[order]))
    noise_sd = float(rng.choice([0.0, 0.01, 0.02, MAX_MYSTERY_NOISE]))
    t_end = span_end(order, a0, k)
    t, a = rate_curve(order, a0, k, t_end)
    a_noisy, dropped = add_noise(a, noise_sd, seed=seed)
    return {
        "t": t,
        "A": a_noisy,
        "dropped": dropped,
        "hidden": {"order": order, "k": k, "a0": a0, "noise_sd": noise_sd},
    }


def displayed_fields(dataset):
    """Return only the fields that may be shown before reveal."""
    return {"t": dataset["t"], "A": dataset["A"], "dropped": dataset["dropped"]}


def feedback(choice_order, dataset):
    """Text comparing the learner's choice with the hidden order."""
    names = {0: "zero", 1: "first", 2: "second"}
    true = dataset["hidden"]["order"]
    if int(choice_order) == true:
        return f"Correct: the hidden order is {names[true]} order."
    return (f"Not this time: you chose {names[int(choice_order)]} order, "
            f"but the hidden order is {names[true]} order. Check which "
            "linearized plot is straight.")
