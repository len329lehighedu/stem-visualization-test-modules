"""Exact soft-margin linear SVM by solving the KKT system on the active sets.

libsvm's SMO stops short of the optimum at large C on overlapping data: measured on the
overlap set (seed 0), its margin at C=100 is 1.6e-5 (relative) above the true optimum, so the
margin would appear to grow with C. Here each training point is classed as bounded (alpha = C,
inside the margin), free (y f = 1, on the margin) or zero (outside). For a fixed partition,
w, b and the free alphas solve one linear system. The partition starts from libsvm's solution
and is corrected until every KKT condition holds, which gives the optimum to rounding error.
"""
import numpy as np
from sklearn.svm import SVC

EPS = 1e-10
MAX_ROUNDS = 200


def solve_linear(x, y, c):
    """Return dict with w, b, alpha (length n) and f = x @ w + b for the soft-margin linear SVM.

    x: (n, 2) training features, y: labels in {-1, +1}, c: C > 0. Raises ValueError when no
    point lies exactly on the margin or the active sets do not settle.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    start = SVC(kernel="linear", C=float(c), tol=1e-8).fit(x, y)
    alpha0 = np.zeros(len(y))
    alpha0[start.support_] = np.abs(start.dual_coef_[0])
    free = (alpha0 > 1e-9) & (alpha0 < c - 1e-9)
    bounded = alpha0 >= c - 1e-9
    zero = ~(free | bounded)
    if not free.any():
        # At small C libsvm can return no point exactly on the margin. The bias needs one,
        # so free the point whose decision value is nearest +-1 and let the iteration correct it.
        nearest = np.argmin(np.abs(y * start.decision_function(x) - 1.0))
        free[nearest], bounded[nearest], zero[nearest] = True, False, False
    for _ in range(MAX_ROUNDS):
        fi, bi = np.where(free)[0], np.where(bounded)[0]
        if len(fi) == 0:
            raise ValueError("No point lies exactly on the margin for this C; the bias cannot be "
                             "fixed. Try another C.")
        w, b, alpha_free = _solve_partition(x, y, c, fi, bi)
        yf = y * (x @ w + b)
        new_free, new_bounded, new_zero = free.copy(), bounded.copy(), zero.copy()
        # A free point with an alpha outside [0, C] belongs to the zero or bounded set.
        for j, i in enumerate(fi):
            if alpha_free[j] < -EPS:
                new_free[i], new_zero[i] = False, True
            elif alpha_free[j] > c + EPS:
                new_free[i], new_bounded[i] = False, True
        # A zero point inside the margin, or a bounded point outside it, becomes free.
        for i in np.where(zero & (yf < 1 - EPS))[0]:
            new_zero[i], new_free[i] = False, True
        for i in np.where(bounded & (yf > 1 + EPS))[0]:
            new_bounded[i], new_free[i] = False, True
        if np.array_equal(new_free, free) and np.array_equal(new_bounded, bounded):
            alpha = np.zeros(len(y))
            alpha[fi] = alpha_free
            alpha[bi] = c
            return {"w": w, "b": b, "alpha": alpha, "f": x @ w + b}
        free, bounded, zero = new_free, new_bounded, new_zero
    raise ValueError("The linear SVM active sets did not settle; try another C.")


def _solve_partition(x, y, c, fi, bi):
    """Solve for w (2), b and the free alphas given the bounded set bi and free set fi."""
    k = len(fi)
    m = np.zeros((k + 3, k + 3))
    rhs = np.zeros(k + 3)
    # w = C * sum_B y x + sum_F alpha y x
    m[0:2, 0:2] = np.eye(2)
    m[0:2, 3:] = -(x[fi] * y[fi, None]).T
    rhs[0:2] = c * (x[bi] * y[bi, None]).sum(axis=0)
    # sum of alpha * y = 0
    m[2, 3:] = y[fi]
    rhs[2] = -c * y[bi].sum()
    # free points lie on the margin: y (x . w + b) = 1
    m[3:, 0:2] = x[fi] * y[fi, None]
    m[3:, 2] = y[fi]
    rhs[3:] = 1.0
    if np.linalg.matrix_rank(m) < k + 3:
        raise ValueError("The margin points do not fix the boundary; try another C.")
    sol = np.linalg.solve(m, rhs)
    return sol[0:2], float(sol[2]), sol[3:]
