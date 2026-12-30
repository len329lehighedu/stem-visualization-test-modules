"""Closed-form Michaelis-Menten model and inhibition laws. No Bokeh import."""
import numpy as np


def michaelis_menten(S, vmax, km):
    """Return v = Vmax*S/(Km+S) for an array of substrate concentrations."""
    S = np.asarray(S, dtype=float)
    return vmax * S / (km + S)


def apparent_parameters(vmax, km, ki, inhibitor_type, I):
    """Return (Vmax_app, Km_app) for competitive or non-competitive inhibition.

    Competitive inhibitors raise the apparent Km and leave Vmax unchanged;
    non-competitive inhibitors lower the apparent Vmax and leave Km unchanged.
    """
    if ki <= 0:
        raise ValueError("Ki must be greater than 0.")
    if I < 0:
        raise ValueError("Inhibitor concentration must be zero or positive.")
    factor = 1.0 + I / ki
    if inhibitor_type == "competitive":
        return vmax, km * factor
    if inhibitor_type == "non-competitive":
        return vmax / factor, km
    raise ValueError("Unknown inhibitor type: %s" % inhibitor_type)


def inhibited_curve(S, vmax, km, ki, inhibitor_type, I):
    """Return the inhibited rate curve evaluated at substrate array S."""
    vmax_app, km_app = apparent_parameters(vmax, km, ki, inhibitor_type, I)
    return michaelis_menten(S, vmax_app, km_app)


def reciprocal_line(vmax_app, km_app):
    """Return (intercept, slope) of the Lineweaver-Burk line 1/v = slope/S + intercept."""
    return 1.0 / vmax_app, km_app / vmax_app


def curve_grid(n=200, s_max=100.0):
    """Fixed log-spaced substrate grid used for drawing smooth curves."""
    return np.logspace(-1, np.log10(s_max), n)
