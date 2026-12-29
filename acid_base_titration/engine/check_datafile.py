"""Validation of learner inputs. Returns readable messages, never raises into the UI."""
import math

CONC_RANGE = (0.001, 1.0)
VOLUME_RANGE = (10.0, 100.0)
PKA_RANGE = (2.0, 12.0)
PKA_IN_RANGE = (2.0, 11.0)
MIN_ROWS = 20


def _finite(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def validate_params(params):
    """Return a list of error messages; empty when the inputs are valid."""
    errors = []
    for key in ("analyte_conc", "titrant_conc"):
        v = params.get(key)
        if not _finite(v):
            errors.append("%s must be a number." % key)
        elif not (CONC_RANGE[0] <= float(v) <= CONC_RANGE[1]):
            errors.append("%s must be between %g and %g mol/L." % (key, *CONC_RANGE))
    v = params.get("analyte_volume_ml")
    if not _finite(v):
        errors.append("Analyte volume must be a number.")
    elif float(v) <= 0:
        errors.append("Analyte volume must be greater than zero.")
    elif not (VOLUME_RANGE[0] <= float(v) <= VOLUME_RANGE[1]):
        errors.append("Analyte volume must be between %g and %g mL." % VOLUME_RANGE)
    if params.get("acid_type") == "weak":
        p = params.get("pka")
        if not _finite(p):
            errors.append("pKa must be a number.")
        elif not (PKA_RANGE[0] <= float(p) <= PKA_RANGE[1]):
            errors.append("pKa must be between %g and %g for a weak analyte." % PKA_RANGE)
    if params.get("analyte_kind") not in (None, "acid", "base"):
        errors.append("Analyte must be an acid or a base.")
    return errors


def validate_indicator_pka(pka_in):
    """Return a list of error messages for an indicator pKa."""
    if not _finite(pka_in):
        return ["Indicator pKa must be a number."]
    if not (PKA_IN_RANGE[0] <= float(pka_in) <= PKA_IN_RANGE[1]):
        return ["Indicator pKa must be between %g and %g." % PKA_IN_RANGE]
    return []


def validate_volume_series(volumes, ph):
    """Check a volume/pH series: finite, non-negative, strictly increasing, >= 20 rows."""
    errors = []
    if len(volumes) < MIN_ROWS:
        errors.append("At least %d rows are needed." % MIN_ROWS)
    try:
        v = [float(x) for x in volumes]
        p = [float(x) for x in ph]
    except (TypeError, ValueError):
        return errors + ["All values must be numeric."]
    if any(not math.isfinite(x) for x in v + p):
        errors.append("All values must be finite.")
    if v and v[0] < 0:
        errors.append("Volume cannot be negative.")
    if any(b <= a for a, b in zip(v, v[1:])):
        errors.append("Volume must be strictly increasing.")
    if any(not (0.0 <= x <= 14.0) for x in p):
        errors.append("pH must be between 0 and 14.")
    return errors
