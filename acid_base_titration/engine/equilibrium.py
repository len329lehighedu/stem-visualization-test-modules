"""Charge-balance pH solver for monoprotic acid/base titrations at 25 C.

Charge balance (water, Kw = 1e-14):
    [H+] + [cation] = [OH-] + [anion]
With h = [H+] the residual f(h) is monotonic in h, so the root is unique and
found on log10(h) in [-14, 0] with brentq.
"""
import math

from scipy.optimize import brentq

KW = 1e-14
LOG_BRACKET = (-14.0, 0.0)
XTOL = 1e-12


def alpha_weak(h, ka):
    """Dissociated fraction of a weak acid HA at [H+] = h."""
    return ka / (ka + h)


def alpha_weak_base_protonated(h, ka_conj):
    """Protonated fraction BH+ of a weak base at [H+] = h (ka_conj is Ka of BH+)."""
    return h / (ka_conj + h)


def residual(log_h, analyte_kind, analyte_strength, ka_or_kb,
             c_analyte, v_analyte_ml, c_titrant, v_added_ml):
    """Charge-balance residual as a function of log10 [H+].

    Strong titrant: its ion is fully present. Analyte acid (HA): anion is
    alpha * C_a; analyte base (B): protonated cation is (1 - alpha_B) fraction.
    Here ka_or_kb is Ka of the acid for acid analytes, and the Ka of the
    conjugate acid BH+ (Kw/Kb) for base analytes.
    """
    h = 10.0 ** log_h
    total = v_analyte_ml + v_added_ml
    ca_eff = c_analyte * v_analyte_ml / total
    cb_eff = c_titrant * v_added_ml / total
    if analyte_kind == "acid":
        anion = ca_eff * (1.0 if analyte_strength == "strong" else alpha_weak(h, ka_or_kb))
        # Titrant base contributes cation; the analyte anion is the negative charge.
        return h + 0.0 - KW / h - cb_eff - anion * 0.0 + (-anion) + cb_eff - cb_eff
    raise ValueError("unreachable")


def _charge_residual(h, kind, strength, k, c_a, v_a, c_t, v_add):
    """Net charge residual f(h) = [H+] - [OH-] + positive titrant ions - anion ions.

    Acid analyte titrated by strong base: the solution charge is
        h + Na+ - OH- - A- = 0,  Na+ = C_t V_add / V,  A- = alpha C_a V_a / V.
    Base analyte titrated by strong acid: the solution charge is
        h + BH+ - OH- - Cl- = 0,  BH+ = (1 - alpha_B) C_a V_a / V, Cl- = C_t V_add / V.
    """
    total = v_a + v_add
    ca_eff = c_a * v_a / total
    ct_eff = c_t * v_add / total
    if kind == "acid":
        frac = 1.0 if strength == "strong" else alpha_weak(h, k)
        return h + ct_eff - KW / h - ca_eff * frac
    frac_bh = 1.0 if strength == "strong" else alpha_weak_base_protonated(h, k)
    return h + ca_eff * frac_bh - KW / h - ct_eff


def solve_ph(analyte_kind, analyte_strength, ka_or_kb, c_analyte, v_analyte_ml,
             c_titrant, v_added_ml):
    """Return the equilibrium pH.

    analyte_kind: "acid" or "base". analyte_strength: "strong" or "weak".
    ka_or_kb: Ka for an acid, Ka of the conjugate acid BH+ for a base (ignored
    when strong). Raises ValueError on invalid input.
    """
    if analyte_kind not in ("acid", "base"):
        raise ValueError("analyte_kind must be 'acid' or 'base'.")
    if analyte_strength not in ("strong", "weak"):
        raise ValueError("analyte_strength must be 'strong' or 'weak'.")
    if c_analyte <= 0 or c_titrant <= 0:
        raise ValueError("Concentrations must be positive.")
    if v_analyte_ml <= 0:
        raise ValueError("Analyte volume must be positive.")
    if v_added_ml < 0:
        raise ValueError("Added volume cannot be negative.")
    if analyte_strength == "weak" and not (ka_or_kb > 0):
        raise ValueError("Weak analyte needs a positive Ka or Kb.")

    k = ka_or_kb if analyte_strength == "weak" else 1.0

    def f(log_h):
        return _charge_residual(10.0 ** log_h, analyte_kind, analyte_strength, k,
                                c_analyte, v_analyte_ml, c_titrant, v_added_ml)

    lo, hi = LOG_BRACKET
    f_lo, f_hi = f(lo), f(hi)
    if f_lo * f_hi > 0:
        # Should not happen for physical inputs; fall back to a safe message.
        raise ValueError("pH could not be bracketed for these inputs.")
    log_h = brentq(f, lo, hi, xtol=XTOL)
    return -log_h


def species_fractions(ph, ka):
    """Return (alpha_HA, alpha_A) for a weak acid at pH ph."""
    h = 10.0 ** (-ph)
    a = alpha_weak(h, ka)
    return 1.0 - a, a


def ph_at_v0_analytic(ka, c):
    """Closed-form starting pH of a weak monoprotic acid (used for oracles)."""
    h = (-ka + math.sqrt(ka * ka + 4.0 * ka * c)) / 2.0
    return -math.log10(h)
