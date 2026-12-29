"""Simulation of a found model with a blow-up guard."""
import numpy as np
from scipy.integrate import solve_ivp

BLOW_UP = 1e6


def simulate_found(xi, term_fn, x0, t_span, dt):
    """Integrate dX/dt = Theta(X) Xi from x0.

    term_fn maps a 1-D state to the library row. Returns (t, states, diverged).
    On blow-up the integration stops and diverged is True; the states up to
    that point are returned.
    """
    xi = np.asarray(xi, dtype=float)

    def rhs(_t, s):
        return term_fn(s) @ xi

    def blow_up(_t, s):
        return np.max(np.abs(s)) - BLOW_UP

    blow_up.terminal = True
    blow_up.direction = 1
    t_eval = np.arange(t_span[0], t_span[1] + 1e-12, dt)
    sol = solve_ivp(rhs, t_span, np.asarray(x0, dtype=float), t_eval=t_eval,
                    method="RK45", rtol=1e-8, atol=1e-10, events=blow_up)
    diverged = bool(sol.t_events[0].size > 0) or not sol.success
    states = sol.y.T
    t = sol.t
    if diverged and states.shape[0] < t_eval.size:
        pad = np.full((t_eval.size - states.shape[0], states.shape[1]), np.nan)
        states = np.vstack([states, pad])
        t = t_eval
    return t, states, diverged
