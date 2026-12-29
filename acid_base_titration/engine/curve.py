"""pH-versus-volume curves, equivalence markers and species amounts.

Each scenario is computed once per parameter tuple and cached.
"""
import numpy as np

from engine.equilibrium import solve_ph

GRID_POINTS = 600
CACHE_LIMIT = 32
# Below this concentration the pH jump at equivalence is short in volume and
# an indicator is hard to match to it.
DILUTE_WARNING_MOL_L = 0.01
DILUTE_WARNING = ("Dilute solutions give a smaller pH jump at equivalence; "
                  "choose the indicator with care.")
_CACHE = {}


def ka_from_pka(pka):
    """Ka from pKa (weak analyte)."""
    return 10.0 ** (-pka)


def param_key(params):
    """Hashable key for a parameter dict."""
    return tuple(sorted((k, float(v) if isinstance(v, (int, float)) else str(v))
                        for k, v in params.items()))


def _ka_or_kb(params):
    """Return the constant entering the solver for the analyte.

    For a weak base the stored pka is the conjugate acid pKa (BH+), so its
    Ka is 10^-pka directly.
    """
    if params["acid_type"] == "strong":
        return 1.0
    return ka_from_pka(float(params["pka"]))


def build_curve(params):
    """Compute the titration curve for a parameter dict.

    Required keys: analyte_kind, acid_type, pka, analyte_conc, titrant_conc,
    analyte_volume_ml. The titrant is always strong and of the opposite kind.
    Returns a dict of numpy arrays and scalars.
    """
    key = param_key(params)
    if key in _CACHE:
        return _CACHE[key]
    kind = params["analyte_kind"]
    strength = params["acid_type"]
    k = _ka_or_kb(params)
    c_a = float(params["analyte_conc"])
    c_t = float(params["titrant_conc"])
    v_a = float(params["analyte_volume_ml"])
    v_eq = c_a * v_a / c_t
    volumes = np.linspace(0.0, 2.5 * v_eq, GRID_POINTS)
    ph = np.array([solve_ph(kind, strength, k, c_a, v_a, c_t, v) for v in volumes])
    ph = np.maximum.accumulate(ph)  # enforce monotonic rise against round-off

    n_a = c_a * v_a / 1000.0  # moles, volume in mL converted to L
    ha, a_minus = _species(kind, n_a, c_t, volumes)
    warnings = [DILUTE_WARNING] if min(c_a, c_t) < DILUTE_WARNING_MOL_L else []

    curve = {
        "volume": volumes,
        "pH": ph,
        "V_eq": v_eq,
        "V_half": v_eq / 2.0,
        "pH_eq": solve_ph(kind, strength, k, c_a, v_a, c_t, v_eq),
        "pH_half": solve_ph(kind, strength, k, c_a, v_a, c_t, v_eq / 2.0),
        "HA_moles": ha,
        "A_moles": a_minus,
        "kind": kind,
        "strength": strength,
        "params": dict(params),
        "n_analyte_mol": n_a,
        "warnings": warnings,
    }
    if len(_CACHE) >= CACHE_LIMIT:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = curve
    return curve


def _species(kind, n_a, c_t, volumes):
    """Stoichiometric amounts (mol) of the acid form and the base form.

    The titrant reacts completely with the analyte, so the two forms always
    sum to n_a (mass balance). For an acid analyte the base form is the salt
    A- made by the base; for a base analyte the acid form is the BH+ made by
    the acid. Using amounts rather than equilibrium fractions keeps the bars
    exact; the Henderson-Hasselbalch check uses the same amounts.
    """
    n_t = c_t * volumes / 1000.0
    converted = np.minimum(n_t, n_a)
    remaining = n_a - converted
    if kind == "acid":
        return remaining, converted
    return converted, remaining


def interpolate_at(curve, volume_ml):
    """Return interpolated pH, HA and A- moles at a volume.

    Volume is clamped to the computed grid.
    """
    vol = curve["volume"]
    v = float(np.clip(volume_ml, vol[0], vol[-1]))
    return {
        "pH": float(np.interp(v, vol, curve["pH"])),
        "volume": v,
        "HA_moles": float(np.interp(v, vol, curve["HA_moles"])),
        "A_moles": float(np.interp(v, vol, curve["A_moles"])),
    }


def equivalence_volume_from_curve(curve):
    """Stoichiometric equivalence volume (mL)."""
    return curve["V_eq"]


def clear_cache():
    """Empty the curve cache (used by tests)."""
    _CACHE.clear()
