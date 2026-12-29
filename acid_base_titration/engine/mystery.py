"""Hidden-concentration (mystery) runs.

The true concentration is stored server-side in a dict keyed by run id and
never returned to the client: client_payload() carries only the volume grid
and the noisy pH readings.
"""
import numpy as np

from engine.curve import build_curve

NOISE_SD = 0.02
TRUE_RANGE = (0.01, 0.5)
ANALYTE_VOLUME_ML = 25.0
TITRANT_CONC = 0.1
MYSTERY_KIND = "acid"
MYSTERY_STRENGTH = "strong"

_RUNS = {}


def _curve_params(c_a):
    """Parameter dict for the mystery titration of a strong acid of concentration c_a."""
    return {
        "analyte_kind": MYSTERY_KIND,
        "acid_type": MYSTERY_STRENGTH,
        "pka": 4.75,
        "analyte_conc": float(c_a),
        "titrant_conc": TITRANT_CONC,
        "analyte_volume_ml": ANALYTE_VOLUME_ML,
    }


def new_run(seed, concentration=None):
    """Create a hidden run with a seeded concentration and noisy pH readings.

    The seed always draws the same random numbers, so an explicit
    concentration (used by tests) changes only the truth, not the noise.
    Returns the client payload (run_id, volume, pH); the truth is not included.
    """
    seed = int(seed)
    rng = np.random.default_rng(seed)
    c_draw = float(rng.uniform(TRUE_RANGE[0], TRUE_RANGE[1]))
    if concentration is None:
        c_true = c_draw
    else:
        c_true = float(concentration)
        if not (np.isfinite(c_true) and c_true > 0):
            raise ValueError("Hidden concentration must be a positive number.")
    curve = build_curve(_curve_params(c_true))
    noise = rng.normal(0.0, NOISE_SD, size=curve["pH"].shape)
    readings = np.clip(curve["pH"] + noise, 0.0, 14.0)
    run_id = "run-%d" % seed
    _RUNS[run_id] = {"c_true": c_true, "volume": curve["volume"], "readings": readings,
                     "seed": seed}
    return client_payload(run_id)


def client_payload(run_id):
    """What the learner may see: run id, volume grid and noisy pH readings."""
    run = _RUNS.get(run_id)
    if run is None:
        raise ValueError("Unknown mystery run.")
    return {"run_id": run_id, "volume": run["volume"], "pH": run["readings"]}


def estimate_veq(run_id, volume_grid=None):
    """Estimate V_eq from the steepest segment of the readings.

    The steepest forward difference of the readings brackets the jump; its
    midpoint is the estimate. A quadratic fit through the pH points was tried
    first but was biased by about one grid step (+1 %) because the jump is
    nearly a step on the grid; the segment midpoint is unbiased to about
    0.05 % here.

    Returns (V_eq_estimate_ml, implied_concentration_mol_per_L).
    """
    run = _RUNS.get(run_id)
    if run is None:
        raise ValueError("Unknown mystery run.")
    vol = run["volume"] if volume_grid is None else np.asarray(volume_grid, float)
    ph = run["readings"]
    slope = np.diff(ph) / np.diff(vol)
    j = int(np.argmax(np.abs(slope)))
    v_peak = float(0.5 * (vol[j] + vol[j + 1]))
    c_est = TITRANT_CONC * v_peak / ANALYTE_VOLUME_ML
    return v_peak, c_est


def submit(run_id, guess):
    """Reveal the true concentration and the learner's relative error.

    guess must be a positive finite number. Returns a dict with the truth
    and relative error.
    """
    run = _RUNS.get(run_id)
    if run is None:
        raise ValueError("No mystery run to submit against.")
    try:
        g = float(guess)
    except (TypeError, ValueError):
        raise ValueError("Type a concentration estimate first.") from None
    if not np.isfinite(g) or g <= 0:
        raise ValueError("Concentration estimate must be a positive number.")
    truth = run["c_true"]
    rel = abs(g - truth) / truth
    return {"truth": truth, "relative_error": rel}


def implied_estimate(run_id):
    """Learner-visible estimate from the readings (no truth involved)."""
    _, c_est = estimate_veq(run_id)
    return c_est


def true_concentration(run_id):
    """Hidden truth; used only by the test suite and by submit()."""
    return _RUNS[run_id]["c_true"]


def clear_runs():
    """Forget every run (tests)."""
    _RUNS.clear()
