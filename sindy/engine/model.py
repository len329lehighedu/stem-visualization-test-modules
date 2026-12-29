"""Engine: loads data, splits it, fits SINDy, refits thresholds, simulates and reports errors."""
import numpy as np

from engine import systems
from engine.check_datafile import parse_csv
from engine.compare import compare_coefficients, coefficient_error, relative_rmse
from engine.derivatives import estimate_derivatives, true_derivatives
from engine.library import build_library
from engine.noise import add_noise
from engine.simulate import simulate_found
from engine.stlsq import stlsq

SYSTEM_SEED = 0
TRAIN_FRACTION_DEFAULT = 0.7


def split_segments(n, train_fraction):
    """Time-based split: the first part trains, the rest validates.

    Returns (start, stop) index pairs. The Data tab marks exactly these
    segments and fit uses the same ones, so the plot and the fit agree.
    """
    n_train = int(np.floor(n * train_fraction))
    return {"train": (0, n_train), "validation": (n_train, n)}


class Engine:
    """Stateless facade over the engine modules; all run state lives in storage."""

    def load_builtin(self, system, noise_percent, seed=SYSTEM_SEED):
        """Generate a built-in trajectory with noise added, plus truth."""
        if system not in systems.SYSTEMS:
            raise ValueError(f"unknown system: {system}")
        t, clean = systems.generate(system, seed)
        noisy = add_noise(clean, noise_percent, seed)
        names = systems.SYSTEMS[system]["names"]
        return {"system": system, "t": t, "states": noisy, "clean": clean,
                "names": names, "true_derivatives": true_derivatives(system, clean),
                "noise_percent": noise_percent, "seed": seed,
                "degree_true": systems.SYSTEMS[system]["degree"]}

    def load_upload(self, file_bytes):
        """Parse and validate an uploaded CSV. Raises ValueError with a readable message."""
        t, states, names = parse_csv(file_bytes)
        return {"system": "upload", "t": t, "states": states, "names": names,
                "clean": None, "true_derivatives": None, "noise_percent": None,
                "seed": None}

    def fit(self, data, degree, use_trig, smoothing_window, threshold, train_fraction):
        """Fit SINDy on the training segment; report train and validation errors.

        Derivatives are estimated separately on each segment, so no filter window
        straddles the split.
        """
        t, states = data["t"], data["states"]
        n = len(t)
        window = int(smoothing_window)
        if not 0 < train_fraction < 1:
            raise ValueError("train_fraction must be between 0 and 1")
        seg = split_segments(n, train_fraction)
        train_sl, val_sl = slice(*seg["train"]), slice(*seg["validation"])
        if train_sl.stop < 10 or (val_sl.stop - val_sl.start) < 10:
            raise ValueError("Not enough samples in the training or validation segment.")
        dxdt = estimate_derivatives(states[train_sl], t[train_sl], window)
        theta, term_names = build_library(states[train_sl], degree, use_trig, data["names"])
        xi = stlsq(theta, dxdt, threshold)
        train_rmse = self._fit_rmse(theta, dxdt, xi)
        val_dxdt = estimate_derivatives(states[val_sl], t[val_sl], window)
        val_theta, _ = build_library(states[val_sl], degree, use_trig, data["names"])
        val_rmse = self._fit_rmse(val_theta, val_dxdt, xi)
        run = {"data": data, "degree": int(degree), "use_trig": bool(use_trig),
               "smoothing_window": window, "threshold": float(threshold),
               "train_fraction": float(train_fraction), "xi_raw": xi,
               "xi_full": xi, "term_names": term_names, "theta_train": theta,
               "dxdt_train": dxdt, "train_sl": train_sl, "val_sl": val_sl,
               "train_rmse": train_rmse, "validation_rmse": val_rmse}
        run.update(self._report(run))
        return run

    def refit_threshold(self, run, threshold):
        """Re-threshold the stored fit without recomputing derivatives or the library."""
        theta, dxdt = run["theta_train"], run["dxdt_train"]
        xi = stlsq(theta, dxdt, threshold)
        new = dict(run)
        new["threshold"] = float(threshold)
        new["xi_raw"] = xi
        new["train_rmse"] = self._fit_rmse(theta, dxdt, xi)
        val_theta, val_dxdt = self._val_matrices(run)
        new["validation_rmse"] = self._fit_rmse(val_theta, val_dxdt, xi)
        new.update(self._report(new))
        return new

    def _val_matrices(self, run):
        data = run["data"]
        t, states = data["t"], data["states"]
        val_sl = run["val_sl"]
        val_dxdt = estimate_derivatives(states[val_sl], t[val_sl], run["smoothing_window"])
        val_theta, _ = build_library(states[val_sl], run["degree"], run["use_trig"], data["names"])
        return val_theta, val_dxdt

    @staticmethod
    def _fit_rmse(theta, dxdt, xi):
        pred = theta @ xi
        return relative_rmse(pred, dxdt)

    def _report(self, run):
        """Comparison with the true law (built-in only) and the found-term lists."""
        data = run["data"]
        names = run["term_names"]
        xi = run["xi_raw"]
        out = {"rows": [], "found": [], "missed": [], "added": [],
               "truth_available": data["system"] != "upload"}
        if out["truth_available"]:
            true = systems.true_coefficients(data["system"], names)
            rows = compare_coefficients(xi, true, names, run["threshold"])
            out["rows"] = rows
            out["coef_error"] = coefficient_error(xi, true)
            out["true_xi"] = true
            for row in rows:
                key = f"{row['term']} in {data['names'][row['state']]}-dot"
                out[row["status"]].append(key)
        else:
            for i, term in enumerate(names):
                for j, state in enumerate(data["names"]):
                    if abs(xi[i, j]) >= run["threshold"]:
                        out["rows"].append({"term": term, "state": j,
                                                 "status": "kept",
                                                 "found": float(xi[i, j]),
                                                 "true": None})
        return out

    def simulate(self, run, x0, t_span, dt):
        """Simulate the found model from x0. Returns (t, states, diverged)."""
        xi = run["xi_raw"]
        term_names = run["term_names"]
        names = run["data"]["names"]
        degree, use_trig = run["degree"], run["use_trig"]

        def term_fn(state):
            row, _ = build_library(np.atleast_2d(state), degree, use_trig, names)
            return row[0]

        if len(term_names) != xi.shape[0]:
            raise ValueError("library and coefficients are out of step")
        return simulate_found(xi, term_fn, x0, t_span, dt)

    def simulate_true_at(self, system, x0, t_eval):
        """Real trajectory of a built-in system from x0 on a grid."""
        return systems.simulate_true(system, x0, t_eval)

    def test_errors(self, run, system_truth=True):
        """Relative RMSE of the found model on new starts against the true system."""
        data = run["data"]
        if data["system"] == "upload":
            raise ValueError("new-start test needs a built-in system")
        spec = systems.SYSTEMS[data["system"]]
        horizon = 2.0 if data["system"] == "lorenz" else 10.0
        dt = spec["dt"]
        t_eval = np.arange(0.0, horizon + 1e-12, dt)
        errors = []
        for x0 in systems.initial_conditions(data["system"]):
            truth = systems.simulate_true(data["system"], x0, t_eval)
            t_sim, pred, diverged = self.simulate(run, x0, (0.0, horizon), dt)
            n = min(len(truth), len(pred))
            if diverged or not np.all(np.isfinite(pred[:n])):
                errors.append(float("inf"))
            else:
                errors.append(relative_rmse(pred[:n], truth[:n]))
        return errors

    def wrong_model_challenge(self, data, t_train, t_test):
        """F10: high-degree library, tiny threshold on the short noisy segment.

        Returns training error (low) next to validation and new-start errors
        (higher), to show that training error alone is misleading.
        """
        t, states = data["t"], data["states"]
        short = slice(0, int(t_train))
        dxdt = estimate_derivatives(states[short], t[short], 15)
        theta, names = build_library(states[short], 5, False, data["names"])
        xi = stlsq(theta, dxdt, 0.001)
        train_err = relative_rmse(theta @ xi, dxdt)
        test_sl = slice(int(t_test), len(t))
        dxdt_t = estimate_derivatives(states[test_sl], t[test_sl], 15)
        theta_t, _ = build_library(states[test_sl], 5, False, data["names"])
        val_err = relative_rmse(theta_t @ xi, dxdt_t)
        return {"training_error": train_err, "validation_error": val_err,
                "term_count": int(np.count_nonzero(xi)), "term_names": names}
