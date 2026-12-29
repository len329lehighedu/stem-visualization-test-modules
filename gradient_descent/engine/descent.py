"""Plain and classical heavy-ball gradient descent.

Update (heavy-ball): v_{k+1} = beta*v_k - lr*grad f(x_k); x_{k+1} = x_k + v_{k+1}.
With beta = 0 this is exactly x_{k+1} = x_k - lr*f'(x_k).
All arithmetic is float64 and deterministic.
"""
import numpy as np

from engine.landscapes import landscape_value_and_grad, reference_minima, LANDSCAPES_1D
from engine.landscapes import BOWL_CURVATURE, VALLEY_CURVATURE_Y
from engine.checks import validate_settings

N_STEPS = 200
DIVERGE_LOSS = 1e6
# Gradient norm below CONVERGED_GRAD means the ball sits at a minimum.
# A gradient between CONVERGED_GRAD and STALL_GRAD at the end means the ball
# is on a nearly flat part (plateau) away from any minimum: it stalls.
CONVERGED_GRAD = 1e-6
STALL_GRAD = 1e-2
STALL_STEP = 1e-9
COLUMNS = ("step", "x", "y", "loss", "grad_norm")


class Engine:
    """Holds the module's computations; the tabs call it through run_descent."""

    def run_descent(self, name, start, lr, beta, n_steps=N_STEPS):
        return run_descent(name, start, lr, beta, n_steps)

    def reference_minima(self, name):
        return reference_minima(name)

    def validate_settings(self, lr, beta, start, name):
        return validate_settings(lr, beta, start, name)

    def stability_limit(self, name, beta):
        return stability_limit(name, beta)


def stability_limit(name, beta):
    """Learning-rate limit 2(1+beta)/h for the bowl (h=2) or the valley (h=25 in y)."""
    h = VALLEY_CURVATURE_Y if name == "valley" else BOWL_CURVATURE
    return 2.0 * (1.0 + beta) / h


def run_descent(name, start, lr, beta, n_steps=N_STEPS):
    """Run descent from start and return (table, flags).

    start is x (1D) or (x, y) (valley). The table is a dict of arrays with the
    columns step, x, y, loss, grad_norm. flags holds diverged, stalled, message.
    Divergence (loss > 1e6 or non-finite) stops the run early.
    """
    if name == "valley":
        x, y = float(start[0]), float(start[1])
    else:
        x, y = float(start), 0.0
    v = 0.0 * x
    vy = 0.0 * y
    rows = []
    diverged = False
    stalled = False
    message = ""

    f0, g0 = _loss_grad(name, x, y)
    rows.append((0, x, y, f0, _gnorm(name, g0)))
    for k in range(1, n_steps + 1):
        f_prev, g = _loss_grad(name, x, y)
        if name == "valley":
            gx, gy = g
            v = beta * v - lr * gx
            vy = beta * vy - lr * gy
            x_new = x + v
            y_new = y + vy
            step_size = max(abs(v), abs(vy))
        else:
            gx = g
            v = beta * v - lr * gx
            x_new = x + v
            y_new = 0.0
            step_size = abs(v)
        x, y = float(x_new), float(y_new)
        f, g = _loss_grad(name, x, y)
        gn = _gnorm(name, g)
        if not np.isfinite(f) or f > DIVERGE_LOSS or not np.isfinite(x) or not np.isfinite(y):
            diverged = True
            message = "Diverged: the loss grew beyond 1e6; the run stopped here."
            break
        rows.append((k, x, y, float(f), float(gn)))
        if step_size < STALL_STEP:
            # the ball no longer moves; further steps would repeat this point
            break

    # Stalled is decided at the end of the run: a plateau keeps a small slope
    # for many steps, and a true minimum has a gradient that is essentially zero.
    last_gn = rows[-1][4]
    if not diverged and CONVERGED_GRAD < last_gn < STALL_GRAD:
        stalled = True
        message = "Stalled: the slope is nearly flat and the ball is not at a minimum."

    arr = np.array(rows, dtype=float)
    table = {c: arr[:, i] for i, c in enumerate(COLUMNS)}
    table["step"] = table["step"].astype(int)
    flags = {"diverged": diverged, "stalled": stalled, "message": message}
    return table, flags


def _loss_grad(name, x, y):
    if name == "valley":
        f, (gx, gy) = landscape_value_and_grad(name, x, y)
        return float(f), (float(gx), float(gy))
    f, g = landscape_value_and_grad(name, x)
    return float(f), float(g)


def _gnorm(name, g):
    if name == "valley":
        return float(np.hypot(g[0], g[1]))
    return abs(float(g))
