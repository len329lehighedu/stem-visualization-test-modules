"""Candidate function library Theta(X): polynomial terms and optional sin/cos."""
import itertools

import numpy as np

MAX_DEGREE = 5


def _monomial_name(exponents, names):
    parts = []
    for name, power in zip(names, exponents):
        if power == 1:
            parts.append(name)
        elif power > 1:
            parts.append(f"{name}^{power}")
    return " ".join(parts) if parts else "1"


def build_library(states, degree, use_trig, names=None):
    """Return the library matrix Theta (N x terms) and the term names.

    Polynomial terms of total degree 1..degree (constant excluded, the models
    have no offset), plus sin(x_i) and cos(x_i) for each state when use_trig.
    """
    states = np.asarray(states, dtype=float)
    n, d = states.shape
    if names is None:
        names = [f"x{i}" for i in range(d)]
    if not 1 <= int(degree) <= MAX_DEGREE:
        raise ValueError(f"degree must be between 1 and {MAX_DEGREE}")
    columns, term_names = [], []
    for power in range(1, int(degree) + 1):
        for combo in itertools.combinations_with_replacement(range(d), power):
            exps = [0] * d
            for idx in combo:
                exps[idx] += 1
            col = np.ones(n)
            for idx in combo:
                col = col * states[:, idx]
            columns.append(col)
            term_names.append(_monomial_name(exps, names))
    if use_trig:
        for i in range(d):
            columns.append(np.sin(states[:, i]))
            term_names.append(f"sin({names[i]})")
            columns.append(np.cos(states[:, i]))
            term_names.append(f"cos({names[i]})")
    return np.column_stack(columns), term_names
