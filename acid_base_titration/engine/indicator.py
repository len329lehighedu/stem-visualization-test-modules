"""Indicator colour, transition band and endpoint.

Colour is a two-colour mixing model: the acid form HIn is yellow-ish and the
base form In- blue-ish; the mix follows alpha_base = 1/(1 + 10^(pKa - pH)).
"""
import numpy as np

INDICATORS = {
    "methyl orange": {"pka": 3.7, "acid": (1.0, 0.4, 0.0), "base": (1.0, 0.85, 0.0)},
    "methyl red": {"pka": 5.1, "acid": (1.0, 0.2, 0.2), "base": (1.0, 1.0, 0.3)},
    "bromothymol blue": {"pka": 7.0, "acid": (1.0, 0.9, 0.2), "base": (0.1, 0.3, 0.9)},
    "phenolphthalein": {"pka": 9.3, "acid": (1.0, 1.0, 1.0), "base": (0.9, 0.1, 0.6)},
    "none": None,
}

INDICATOR_NAMES = list(INDICATORS.keys())


def base_fraction(ph, pka_in):
    """Fraction of the indicator in its base form at pH ph."""
    ph = np.asarray(ph, dtype=float)
    return 1.0 / (1.0 + 10.0 ** (pka_in - ph))


def colour_at(ph, name):
    """RGB tuple in [0, 1] for the indicator at pH ph (array or scalar)."""
    spec = INDICATORS.get(name)
    if spec is None:
        return None
    f = base_fraction(ph, spec["pka"])
    a = np.array(spec["acid"], dtype=float)
    b = np.array(spec["base"], dtype=float)
    if np.ndim(f) == 0:
        return tuple(float(x) for x in ((1 - f) * a + f * b))
    f = np.asarray(f)[..., None]
    return (1 - f) * a + f * b


def transition_band(name):
    """pH range (pKa - 1, pKa + 1) of the colour change, or None."""
    spec = INDICATORS.get(name)
    if spec is None:
        return None
    return spec["pka"] - 1.0, spec["pka"] + 1.0


def endpoint_and_band(curve, name):
    """Return endpoint volume, band volumes, colour along the curve, and error.

    The endpoint is the volume where the indicator is 50 % converted, i.e.
    pH equals the indicator pKa (found on the grid by linear interpolation).
    Error is endpoint minus the stoichiometric equivalence volume.
    """
    if name == "none" or name not in INDICATORS:
        return {"endpoint": None, "band": None, "colour": None,
                "error_ml": None, "message": "No indicator selected."}
    pka_in = INDICATORS[name]["pka"]
    vol = curve["volume"]
    ph = curve["pH"]
    colour = colour_at(ph, name)
    endpoint = _crossing(vol, ph, pka_in)
    lo, hi = transition_band(name)
    band_lo = _crossing(vol, ph, lo)
    band_hi = _crossing(vol, ph, hi)
    error = None if endpoint is None else endpoint - curve["V_eq"]
    msg = ""
    if endpoint is None:
        msg = "Indicator transition lies outside the curve."
    elif error is not None and abs(error) > 0.02 * max(curve["V_eq"], 1e-12):
        msg = ("Endpoint differs from the equivalence volume by %.2f mL "
               "(indicator range does not match the jump)." % error)
    return {"endpoint": endpoint, "band": (band_lo, band_hi), "colour": colour,
            "error_ml": error, "message": msg}


def _crossing(vol, ph, target):
    """Volume where the pH curve first reaches target (linear interpolation)."""
    if target is None:
        return None
    idx = np.where(ph >= target)[0]
    if idx.size == 0:
        return None
    i = idx[0]
    if i == 0:
        return float(vol[0])
    x0, x1 = vol[i - 1], vol[i]
    y0, y1 = ph[i - 1], ph[i]
    if y1 == y0:
        return float(x1)
    return float(x0 + (target - y0) * (x1 - x0) / (y1 - y0))


def flask_colour(ph, name):
    """Solution colour for the flask image at pH ph (RGB array in [0, 1])."""
    c = colour_at(ph, name)
    if c is None:
        return np.array([0.85, 0.9, 1.0])  # clear water-blue when no indicator
    return np.asarray(c, dtype=float)
