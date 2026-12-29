"""Engine: fits STLSQ models per split, validates by rollout, and simulates fitted runs."""
import itertools
import time

import numpy as np
from scipy.integrate import solve_ivp

from engine import systems
from engine.library import build_library
from engine.derivatives import estimate_derivatives
from engine.stlsq import stlsq
from engine.metrics import state_rmse, pointwise_rmse, rollout_rmse
from engine.ensemble import fit_ensemble
from engine.splits import split_indices, training_runs, validation_runs, check_split_settings

SOLVER_RTOL = 1e-8
SOLVER_ATOL = 1e-10
DIVERGENCE_CUTOFF = 1e6
WALL_TIME_CAP = 5.0
MAX_RUN_HISTORY = 50
ENSEMBLE_MIN_ROWS = 10
DISAGREE_FACTOR = 2.0
# Rollout errors below this are numerically negligible (noise-free fits); ratios of
# such values are meaningless, so they never trigger the disagreement message.
ERROR_NOISE_FLOOR = 1e-3


class Engine:
    """Stateless scientific engine; per-session run storage lives in the caller."""

    def __init__(self):
        self._counter = itertools.count(1)

    def fit(self, data, config):
        """Fit a SINDy model to observed data.

        data: dict with keys 't' (m,), 'observed' (m, n), 'state_names' list, 'source' str,
        and optionally 'clean' (m, n) for built-ins. config: dict with noise_sd, seed,
        train_fraction, poly_degree, use_fourier, threshold, ridge_alpha, derivative_method,
        system, and optionally split_type ('time' default, 'random_sample', 'random_block'),
        block_length (default 20), ensemble_mode ('off' or 'on'), ensemble_size, inclusion_cutoff,
        ensemble_seed (resampling only; default: seed) and aggregation ('median' or 'mean').
        The time split path is the original code, so time results are bit-identical.
        Returns a RunResult dict.
        """
        t = np.asarray(data["t"], dtype=float)
        Y = np.asarray(data["observed"], dtype=float)
        state_names = list(data["state_names"])
        m = t.size
        if Y.shape[0] != m:
            raise ValueError("time and observation lengths differ")
        split_type = str(config.get("split_type", "time"))
        block_length = int(config.get("block_length", 20))
        seed = int(config["seed"])
        dt = float(np.median(np.diff(t)))
        frac = float(config["train_fraction"])

        if split_type == "time":
            n_train = int(round(frac * m))
            n_train = min(max(n_train, 10), m - 10)
            Y_tr, Y_va = Y[:n_train], Y[n_train:]
            t_va = t[n_train:]
            dX_tr, sl_tr = estimate_derivatives(Y_tr, dt, config["derivative_method"])
            X_tr = Y_tr[sl_tr]
            Theta_tr, term_names = build_library(X_tr, config["poly_degree"], config["use_fourier"],
                                                 names=state_names)
            Xi, active = stlsq(Theta_tr, dX_tr, float(config["threshold"]),
                               float(config["ridge_alpha"]))
            val_time = t_va
            val_obs = Y_va
            split_info = {"split_type": "time", "train_idx": np.arange(n_train),
                          "val_idx": np.arange(n_train, m)}
            tr_runs = [(0, n_train)]
            va_runs = [(n_train, m)]
            val_idx_all = np.arange(n_train, m)
            train_idx_all = np.arange(n_train)
        else:
            train_idx, val_idx = split_indices(m, split_type, frac, block_length, seed)
            Y_tr = Y[train_idx]
            dX_tr, sl_tr = estimate_derivatives(Y[:0] if False else Y, dt, config["derivative_method"])
            # Derivatives are computed on the full segment, then rows are selected by split.
            Xfull = Y
            dfull, slf = estimate_derivatives(Xfull, dt, config["derivative_method"])
            usable = np.arange(slf.start, slf.stop)
            Xu = Xfull[usable]
            in_train = np.zeros(m, dtype=bool)
            in_train[train_idx] = True
            tr_mask = in_train[usable]
            va_mask = ~tr_mask
            if tr_mask.sum() < 10 or va_mask.sum() < 1:
                raise ValueError("split leaves too few usable rows to fit")
            Theta_all, term_names = build_library(Xu, config["poly_degree"], config["use_fourier"],
                                                  names=state_names)
            Xi, active = stlsq(Theta_all[tr_mask], dfull[tr_mask], float(config["threshold"]),
                               float(config["ridge_alpha"]))
            val_idx_all = val_idx
            train_idx_all = train_idx
            val_time = t
            val_obs = Y
            split_info = {"split_type": split_type, "train_idx": train_idx, "val_idx": val_idx}
            tr_runs = training_runs(train_idx)
            va_runs = validation_runs(val_idx)
            Y_va = Y[val_idx]
            t_va = t[val_idx]
            dfull_va = dfull
            Theta_va = Theta_all

        run_id = "run%03d" % next(self._counter)
        run = {
            "run_id": run_id,
            "system": config["system"],
            "noise_sd": float(config["noise_sd"]),
            "seed": seed,
            "train_fraction": frac,
            "poly_degree": int(config["poly_degree"]),
            "use_fourier": bool(config["use_fourier"]),
            "threshold": float(config["threshold"]),
            "ridge_alpha": float(config["ridge_alpha"]),
            "derivative_method": config["derivative_method"],
            "state_names": state_names,
            "term_names": term_names,
            "coefficients": Xi,
            "active": active,
            "dt": dt,
            "split_type": split_type,
            "block_length": block_length,
            "split_info": split_info,
            "train_runs": tr_runs,
            "val_runs": va_runs,
            "t_train_end": float(t[n_train - 1]) if split_type == "time" else float(t[train_idx.max()]),
            "t_val": t_va if split_type == "time" else t[val_idx],
            "observed_val": Y_va if split_type != "time" else Y_va,
            "source": data.get("source", "built-in"),
            "solver": "RK45 rtol %g atol %g, cutoff |x|>%g" % (SOLVER_RTOL, SOLVER_ATOL, DIVERGENCE_CUTOFF),
            "clean": data.get("clean"),
        }
        run["equations"] = self.equations_text(run)
        # Validation: roll out from the first validation observation.
        if split_type == "time":
            status, pred = self.simulate(run, Y_va[0], t_va)
            run["val_status"] = status
            run["val_pred"] = pred
            run["val_rmse"] = state_rmse(pred, Y_va) if status == "ok" else float("nan")
        else:
            status, pred = self.simulate(run, Y[val_idx[0]], t[val_idx])
            run["val_status"] = status
            run["val_pred"] = pred
            run["val_rmse"] = float("nan")
            run["val_pred_full"] = None
            if status == "ok":
                run["val_rmse"] = self._rollout_on_runs(run, Y, t, va_runs)
            run["pointwise_rmse"] = pointwise_rmse(
                Theta_va[va_mask] @ Xi, dfull_va[va_mask], np.arange(int(va_mask.sum()))) if split_type != "time" else float("nan")

        if str(config.get("ensemble_mode", "off")) == "on":
            run["ensemble_mode"] = "on"
            run["ensemble"] = self._fit_ensemble_on_train(
                Y, t, dt, config, term_names, state_names, split_type, block_length, seed)
            run["inclusion_cutoff"] = float(config.get("inclusion_cutoff", 0.6))
            self._forecast_ensemble(run, Y, t, str(config.get("aggregation", "median")))
        return run

    def _forecast_ensemble(self, run, Y, t, aggregation):
        """Roll out the aggregated ensemble model on the held-out rows, as fit() does for the single model.

        The aggregated model keeps the terms at or above the inclusion cutoff, each with its median
        or mean coefficient over the members. Adds 'aggregation', 'coefficients', 'val_status',
        'val_pred' and 'val_rmse' to run['ensemble']; the single fit's own results stay as they are.
        """
        ens = run["ensemble"]
        if aggregation not in ("median", "mean"):
            raise ValueError("aggregation must be 'median' or 'mean'; got %r" % aggregation)
        ens["aggregation"] = aggregation
        ens["coefficients"] = np.where(ens["robust"], ens[aggregation + "_coef"], 0.0)
        model = dict(run, coefficients=ens["coefficients"])
        val_idx = run["split_info"]["val_idx"]
        ens["val_status"], ens["val_pred"] = self.simulate(model, Y[val_idx[0]], t[val_idx])
        ens["val_rmse"] = float("nan")
        if ens["val_status"] == "ok":
            ens["val_rmse"] = (state_rmse(ens["val_pred"], Y[val_idx]) if run["split_type"] == "time"
                               else self._rollout_on_runs(model, Y, t, run["val_runs"]))

    def _rollout_on_runs(self, run, Y, t, va_runs):
        """Pool rollout RMSE over held-out runs of length >= 2; 'n/a' is returned when none exist."""
        items = []
        for a, b in va_runs:
            status, pred = self.simulate(run, Y[a], t[a:b])
            if status != "ok":
                return float("nan")
            items.append((Y[a:b], pred))
        return rollout_rmse(items)

    def compare_splits(self, data, config):
        """Fit all three split types with shared settings; return per-split results and a message.

        Returns dict with 'results' (split -> dict of rollout_rmse, pointwise_rmse, support, status)
        and 'message' (str or None) that reports differing supports or errors more than 2x apart.
        Rollout errors below ERROR_NOISE_FLOOR are treated as agreement: at that scale the
        ratio of two errors carries no information about the split.
        """
        results = {}
        for st in ("time", "random_sample", "random_block"):
            cfg = dict(config)
            cfg["split_type"] = st
            cfg["ensemble_mode"] = "off"
            run = self.fit(data, cfg)
            support = frozenset(zip(*[a.tolist() for a in np.nonzero(run["coefficients"])]))
            results[st] = dict(rollout_rmse=run["val_rmse"], pointwise_rmse=run.get("pointwise_rmse", float("nan")),
                               support=support, terms=run["equations"], status=run["val_status"])
        supports = {v["support"] for v in results.values()}
        errs = [v["rollout_rmse"] for v in results.values()
                if np.isfinite(v["rollout_rmse"]) and v["rollout_rmse"] > ERROR_NOISE_FLOOR]
        msgs = []
        if len(supports) > 1:
            msgs.append("The surviving terms differ between splits, so the split changes the equation.")
        if errs and max(errs) / min(errs) > DISAGREE_FACTOR:
            msgs.append("Rollout errors differ by more than %gx between splits." % DISAGREE_FACTOR)
        return dict(results=results, message=" ".join(msgs) if msgs else None)

    def _fit_ensemble_on_train(self, Y, t, dt, config, term_names, state_names, split_type, block_length, seed):
        """Bootstrap the training runs of the chosen split only; derivatives computed per segment first."""
        m = Y.shape[0]
        if split_type == "time":
            n_train = int(round(float(config["train_fraction"]) * m))
            n_train = min(max(n_train, 10), m - 10)
            train_idx = np.arange(n_train)
        else:
            train_idx, _ = split_indices(m, split_type, float(config["train_fraction"]), block_length, seed)
        dfull, slf = estimate_derivatives(Y, dt, config["derivative_method"])
        usable = np.arange(slf.start, slf.stop)
        Xu = Y[usable]
        Theta_all, _ = build_library(Xu, config["poly_degree"], config["use_fourier"], names=state_names)
        in_train = np.zeros(m, dtype=bool)
        in_train[train_idx] = True
        segments = []
        for a, b in training_runs(train_idx):
            rows = np.flatnonzero((usable >= a) & (usable < b))
            if rows.size >= 2:
                segments.append((Theta_all[rows], dfull[rows]))
        if not segments:
            raise ValueError("no training segment is long enough for the ensemble")
        return fit_ensemble(segments, term_names, float(config["threshold"]),
                            float(config["ridge_alpha"]), int(config.get("ensemble_size", 30)),
                            int(config.get("ensemble_seed", seed)), ENSEMBLE_MIN_ROWS, block_fraction=0.05,
                            cutoff=float(config.get("inclusion_cutoff", 0.6)))

    def simulate(self, run, x0, t_grid):
        """Roll out the discovered model from x0 on t_grid.

        Returns (status, trajectory) where status is 'ok', 'diverged' or 'timeout'.
        Never raises; on failure the trajectory is None.
        """
        try:
            t_grid = np.asarray(t_grid, dtype=float)
            x0 = np.asarray(x0, dtype=float)
            Xi = run["coefficients"]
            term_names = run["term_names"]
            state_names = run["state_names"]
            n = len(state_names)
            if x0.shape != (n,):
                return "diverged", None
            rhs = _make_rhs(Xi, term_names, state_names)
            start = time.monotonic()
            diverged = {"flag": False}

            def event_div(t, x):
                return DIVERGENCE_CUTOFF - np.max(np.abs(x))
            event_div.terminal = True

            def guarded(t, x):
                if time.monotonic() - start > WALL_TIME_CAP:
                    raise TimeoutError()
                return rhs(t, x)

            try:
                sol = solve_ivp(guarded, (t_grid[0], t_grid[-1]), x0, t_eval=t_grid,
                                method="RK45", rtol=SOLVER_RTOL, atol=SOLVER_ATOL,
                                events=event_div)
            except TimeoutError:
                return "timeout", None
            if sol.t_events and len(sol.t_events[0]) > 0:
                diverged["flag"] = True
            if diverged["flag"] or not sol.success:
                if time.monotonic() - start > WALL_TIME_CAP:
                    return "timeout", None
                return "diverged", None
            traj = sol.y.T
            if traj.shape[0] != t_grid.size or not np.all(np.isfinite(traj)):
                return "diverged", None
            return "ok", traj
        except Exception:
            return "diverged", None

    def equations_text(self, run):
        """Return one formatted equation string per state."""
        Xi = run["coefficients"]
        names = run["term_names"]
        out = []
        for k, s in enumerate(run["state_names"]):
            parts = []
            for j in np.flatnonzero(Xi[:, k]):
                c = Xi[j, k]
                parts.append("%+.4g %s" % (c, names[j]))
            body = " ".join(parts) if parts else "0"
            out.append("d%s/dt = %s" % (s, body))
        return out


def _make_rhs(Xi, term_names, state_names):
    """Build a vectorized RHS f(t, x) from the coefficient matrix and term names."""
    exps = []
    fourier = []
    for name in term_names:
        if name.startswith("sin(") or name.startswith("cos("):
            fourier.append((name[:3], state_names.index(name[4:-1])))
            exps.append(None)
        else:
            e = [0] * len(state_names)
            if name != "1":
                for tok in name.split(" "):
                    if "^" in tok:
                        var, p = tok.split("^")
                        e[state_names.index(var)] += int(p)
                    else:
                        e[state_names.index(tok)] += 1
            exps.append(e)
            fourier.append(None)

    def rhs(t, x):
        feats = np.empty(len(term_names))
        for j, (e, f) in enumerate(zip(exps, fourier)):
            if e is None:
                kind, idx = f
                feats[j] = np.sin(x[idx]) if kind == "sin" else np.cos(x[idx])
            else:
                feats[j] = np.prod(x ** np.asarray(e))
        return feats @ Xi
    return rhs
