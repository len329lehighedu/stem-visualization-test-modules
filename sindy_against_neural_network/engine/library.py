"""Candidate function library: monomials up to a degree, optionally with sin and cos terms."""
import itertools

import numpy as np

MAX_TERMS = 500


def _monomial_exponents(n_states, degree):
    """Exponent tuples for all monomials of total degree <= degree, including the constant."""
    exps = []
    for total in range(degree + 1):
        for combo in itertools.combinations_with_replacement(range(n_states), total):
            e = [0] * n_states
            for idx in combo:
                e[idx] += 1
            exps.append(tuple(e))
    return exps


def _exp_name(exp, names):
    parts = []
    for e, nm in zip(exp, names):
        if e == 1:
            parts.append(nm)
        elif e > 1:
            parts.append("%s^%d" % (nm, e))
    return " ".join(parts) if parts else "1"


def build_library(X, degree, use_fourier, names=None):
    """Return (Theta, term_names) for state matrix X of shape (m, n).

    Columns are monomials up to `degree` (constant first), then sin(x_i) and cos(x_i)
    for each state when use_fourier is True. Raises ValueError if the term count exceeds 500.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("state matrix must be two-dimensional")
    m, n = X.shape
    if names is None:
        names = ["x%d" % (i + 1) for i in range(n)]
    degree = int(degree)
    if degree < 1 or degree > 5:
        raise ValueError("polynomial degree must be between 1 and 5")
    exps = _monomial_exponents(n, degree)
    cols = []
    term_names = []
    for exp in exps:
        col = np.ones(m)
        for j, e in enumerate(exp):
            if e:
                col = col * X[:, j] ** e
        cols.append(col)
        term_names.append(_exp_name(exp, names))
    if use_fourier:
        for j in range(n):
            cols.append(np.sin(X[:, j]))
            term_names.append("sin(%s)" % names[j])
            cols.append(np.cos(X[:, j]))
            term_names.append("cos(%s)" % names[j])
    if len(term_names) > MAX_TERMS:
        raise ValueError("library has %d terms, above the limit of %d; lower the polynomial degree"
                         % (len(term_names), MAX_TERMS))
    return np.column_stack(cols), term_names
