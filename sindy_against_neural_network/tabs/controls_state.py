"""Shared run-selection helpers used by the Test and Predict tabs; split option helpers for Train."""

import numpy as np

from engine import systems

# Starting points away from each system's equilibria (Van der Pol's origin is an equilibrium),
# and the range each state's start can be set in.
SYSTEM_START = {"van_der_pol": (2.0, 0.0), "pendulum": (2.0, 0.0), "lorenz": (-8.0, 7.0, 27.0)}
SYSTEM_RANGE = {"lorenz": ((-20.0, 20.0), (-30.0, 30.0), (0.0, 50.0))}
DEFAULT_RANGE = (-3.0, 3.0)

UPLOAD_NOTE = ("Uploaded data has no true system: comparison is against the observed data only, "
               "and forecasts beyond the data length cannot be compared.")

SPLIT_OPTIONS = [("time", "Time-based (earlier trains, later validates)"),
                 ("random_sample", "Random samples"),
                 ("random_block", "Random blocks")]


def run_options(storage):
    """Return (value, label) pairs for the run select, newest first."""
    opts = []
    for rid in reversed(storage["order"]):
        run = storage["runs"].get(rid)
        if run is None:
            continue
        label = "%s  %s  deg %d  thr %g" % (rid, run["system"], run["poly_degree"], run["threshold"])
        opts.append((rid, label))
    return opts


def is_upload(run):
    """True when the run came from an uploaded CSV."""
    return run.get("source") == "upload"


def has_truth(run):
    """True when the run's system is built in, so its true equations are known."""
    return not is_upload(run) and run["system"] in systems.SYSTEMS


def start_point(run):
    """The start that suits a run, one value per state: its system's own, or the first held-out measurement."""
    if has_truth(run):
        return np.array(SYSTEM_START.get(run["system"], systems.SYSTEMS[run["system"]]["ic"]), dtype=float)
    return np.array(run["observed_val"][0], dtype=float)


def start_ranges(run):
    """One (low, high) per state for the starting point."""
    if has_truth(run):
        return SYSTEM_RANGE.get(run["system"], (DEFAULT_RANGE,) * len(run["state_names"]))
    seen = np.asarray(run.get("observed_all", run["observed_val"]), dtype=float)
    low, high = seen.min(axis=0), seen.max(axis=0)
    margin = np.where(high > low, 0.1 * (high - low), 1.0)
    return list(zip((low - margin).tolist(), (high + margin).tolist()))


def is_measured_start(run, x0):
    """True when x0 is the first held-out measurement, to the digits the page shows."""
    start = start_point(run)
    size = np.maximum(np.abs(np.asarray(run["observed_val"])).max(axis=0), 1e-12)
    return bool(np.all(np.abs(np.asarray(x0) - start) <= 2e-3 * size))


def start_text(x0):
    """The starting point as comma-separated numbers."""
    return ", ".join("%.4g" % v for v in x0)


def run_text(run, x0):
    """What a plot shows, for its title: the run, its system and where it started."""
    return "%s (%s) from (%s)" % (run["run_id"], run["system"], start_text(x0))


def block_length_visible(split_type):
    """The block-length slider is shown only for the random block split."""
    return split_type == "random_block"
