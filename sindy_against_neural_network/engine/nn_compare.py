"""Neural network versus SINDy comparison: budget checks, deterministic MLP fit, rollouts and error curves.

Never imports Bokeh. torch is imported lazily so a missing or broken torch becomes a visible message.
"""
import numpy as np
from scipy.integrate import solve_ivp

from engine import systems
from engine.derivatives import estimate_derivatives, SG_WINDOW
from engine.metrics import state_rmse
from engine.splits import training_runs, split_indices

WIDTH_MIN, WIDTH_MAX = 4, 128
EPOCHS_MIN, EPOCHS_MAX = 50, 3000
SEED_MIN, SEED_MAX = 0, 9999
BUDGET_SECONDS = 20.0
MIN_ROWS = 30
LEARNING_RATE = 0.01
DIVERGENCE_FACTOR = 10.0
DIVERGENCE_CUTOFF = 1e6
SOLVER_RTOL = 1e-8
SOLVER_ATOL = 1e-10
# Cost of one epoch in seconds per (row * (width^2 + 4 width)). Measured on the development machine:
# 32 neurons, 800 epochs, 1400 rows took 2.2 s, which is 2.2e-9 per unit. The constant is set about
# five times above that, so a slower laptop still stays inside the 20 s budget.
SECONDS_PER_UNIT = 1e-8


def estimate_train_seconds(hidden_width, epochs, n_rows):
    """Conservative time estimate for training the network with the given settings."""
    width = float(hidden_width)
    return float(epochs) * float(n_rows) * (width * width + width * 4.0) * SECONDS_PER_UNIT


def check_nn_settings(hidden_width, epochs, seed, n_rows):
    """Return a list of messages for invalid or over-budget settings; empty when valid. Never raises."""
    msgs = []
    try:
        w = int(hidden_width)
        e = int(epochs)
        s = int(seed)
    except (TypeError, ValueError):
        return ["Width, epochs and seed must be whole numbers."]
    if w < WIDTH_MIN or w > WIDTH_MAX:
        msgs.append("Network width must be between %d and %d; got %d." % (WIDTH_MIN, WIDTH_MAX, w))
    if e < EPOCHS_MIN or e > EPOCHS_MAX:
        msgs.append("Training length must be between %d and %d epochs; got %d." % (EPOCHS_MIN, EPOCHS_MAX, e))
    if s < SEED_MIN or s > SEED_MAX:
        msgs.append("Seed must be an integer between %d and %d; got %d." % (SEED_MIN, SEED_MAX, s))
    if n_rows < MIN_ROWS:
        msgs.append("Too few training rows (%d); at least %d are needed after derivative edge dropping."
                    % (n_rows, MIN_ROWS))
    if not msgs and w <= WIDTH_MAX and e >= EPOCHS_MIN:
        est = estimate_train_seconds(w, e, n_rows)
        if est > BUDGET_SECONDS:
            msgs.append("Estimated training time %.1f s is over the %.0f s budget; lower the width or epochs."
                        % (est, BUDGET_SECONDS))
    return msgs


def fit_mlp(X, Y, hidden_width, epochs, seed):
    """Train n -> w -> w -> n tanh MLP with full-batch Adam on MSE. Inputs and targets must be standardised.

    Returns dict with 'predict' (callable on standardised X), 'loss' (one value per epoch) and 'seed'.
    """
    try:
        import torch
    except Exception as exc:  # torch missing or broken on this platform
        raise RuntimeError("PyTorch could not be imported: %s" % exc) from None
    torch.set_num_threads(1)
    torch.manual_seed(int(seed))
    torch.use_deterministic_algorithms(True)
    X_t = torch.tensor(np.asarray(X, dtype=float), dtype=torch.float64)
    Y_t = torch.tensor(np.asarray(Y, dtype=float), dtype=torch.float64)
    n_in, n_out = X_t.shape[1], Y_t.shape[1]
    w = int(hidden_width)
    net = torch.nn.Sequential(
        torch.nn.Linear(n_in, w), torch.nn.Tanh(),
        torch.nn.Linear(w, w), torch.nn.Tanh(),
        torch.nn.Linear(w, n_out),
    ).double()
    opt = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    loss_hist = []
    for _ in range(int(epochs)):
        opt.zero_grad()
        loss = torch.mean((net(X_t) - Y_t) ** 2)
        loss.backward()
        opt.step()
        loss_hist.append(float(loss.detach()))

    def predict(Xq):
        with torch.no_grad():
            return net(torch.tensor(np.asarray(Xq, dtype=float), dtype=torch.float64)).numpy()

    return {"predict": predict, "loss": np.asarray(loss_hist), "seed": int(seed)}


def _standardise(A, mean, std):
    return (A - mean) / std


def _rollout(rhs, x0, t_grid, cutoff=DIVERGENCE_CUTOFF):
    """Integrate dx/dt = rhs(x) from x0 on t_grid. Returns (status, traj, divergence_time)."""
    t_grid = np.asarray(t_grid, dtype=float)
    x0 = np.asarray(x0, dtype=float)

    def event(t, x):
        return cutoff - np.max(np.abs(x))
    event.terminal = True
    try:
        sol = solve_ivp(lambda t, x: rhs(x), (t_grid[0], t_grid[-1]), x0, t_eval=t_grid,
                        method="RK45", rtol=SOLVER_RTOL, atol=SOLVER_ATOL, events=event)
    except Exception:
        return "diverged", None, float(t_grid[0])
    if sol.t_events and len(sol.t_events[0]) > 0:
        return "diverged", None, float(sol.t_events[0][0])
    if not sol.success or sol.y.shape[1] != t_grid.size or not np.all(np.isfinite(sol.y)):
        t_bad = float(sol.t[-1]) if sol.t.size else float(t_grid[0])
        return "diverged", None, t_bad
    return "ok", sol.y.T, None


def _sindy_rhs(Xi, term_names, state_names):
    from engine.model import _make_rhs
    rhs = _make_rhs(Xi, term_names, state_names)
    return lambda x: rhs(0.0, x)


def _time_cut(run):
    """Earlier rows train, later rows forecast, with the run's own train fraction.

    The comparison always forecasts over one contiguous span. A random split would scatter the
    forecast over the whole trajectory, so both models use the time cut here, whatever the Train-tab split.
    For a time-split run this is the same cut the Train tab used.
    """
    m = np.asarray(run["t_all"]).size
    return split_indices(m, "time", float(run["train_fraction"]), 20, 0)


def _training_data(run, train_idx):
    """Training rows of the stored run, with derivative targets computed inside each training run.

    Derivatives are taken per contiguous training run, so no validation sample feeds a training
    target (the row next to the split would otherwise differentiate across it).
    Returns (X_tr, dX_tr); raises ValueError when no run is long enough to differentiate.
    """
    Y = np.asarray(run["observed_all"], dtype=float)
    dt = float(run["dt"])
    method = run["derivative_method"]
    min_len = SG_WINDOW if method == "savgol" else 3
    Xs, dXs = [], []
    for a, b in training_runs(train_idx):
        if b - a < min_len:
            continue
        seg = Y[a:b]
        dX, sl = estimate_derivatives(seg, dt, method)
        Xs.append(seg[sl])
        dXs.append(dX)
    if not Xs:
        raise ValueError("no training segment is long enough to estimate derivatives")
    return np.vstack(Xs), np.vstack(dXs)


def compare_fit(run, network_settings):
    """Fit the network on the run's training rows and roll out both models.

    run: stored Train-tab run with 'observed_all', 't_all', 'dt', 'derivative_method', 'split_info',
    'coefficients', 'term_names', 'state_names', 'system', 'source' and 'clean' (None for uploads).
    network_settings: dict with hidden_width, epochs, seed.
    Forecast errors are measured against the noise-free truth when the system is built in, and
    against the observed data for uploads. Training RMSE is always against the observed data.
    Returns a dict; on a refused setting it returns {'message': ...} and trains nothing.
    """
    try:
        train_idx, val_idx = _time_cut(run)
        X_tr, dX_tr = _training_data(run, train_idx)
    except ValueError as exc:
        return {"message": str(exc)}
    split_note = None
    if run.get("split_type", "time") != "time":
        split_note = ("The comparison uses a time-based cut with the same train fraction (%.2f): the earlier "
                      "rows train and the later rows are forecast. The Train-tab %s split is not used here."
                      % (float(run["train_fraction"]), run["split_type"]))
    msgs = check_nn_settings(network_settings["hidden_width"], network_settings["epochs"],
                             network_settings["seed"], X_tr.shape[0])
    if msgs:
        return {"message": " ".join(msgs)}
    mean_x, std_x = X_tr.mean(axis=0), X_tr.std(axis=0)
    mean_y, std_y = dX_tr.mean(axis=0), dX_tr.std(axis=0)
    std_x = np.where(std_x > 0, std_x, 1.0)
    std_y = np.where(std_y > 0, std_y, 1.0)
    try:
        net = fit_mlp(_standardise(X_tr, mean_x, std_x), _standardise(dX_tr, mean_y, std_y),
                      network_settings["hidden_width"], network_settings["epochs"], network_settings["seed"])
    except RuntimeError as exc:
        return {"message": str(exc)}

    def net_rhs(x):
        xs = _standardise(np.asarray(x, dtype=float)[None, :], mean_x, std_x)
        return (net["predict"](xs)[0] * std_y) + mean_y

    sindy_rhs = _sindy_rhs(run["coefficients"], run["term_names"], run["state_names"])
    Y_all = np.asarray(run["observed_all"], dtype=float)
    t_all = np.asarray(run["t_all"], dtype=float)
    # Built-in systems have a known noise-free truth, which the forecast error is measured against.
    truth_all = np.asarray(run["clean"], dtype=float) if run.get("clean") is not None else Y_all
    t_fit, t_fore = t_all[train_idx], t_all[val_idx]
    x0_fit, x0_fore = Y_all[train_idx[0]], Y_all[val_idx[0]]
    truth_fore = truth_all[val_idx]

    out = {"message": None, "split_note": split_note, "loss": net["loss"], "t_fit": t_fit, "t_fore": t_fore,
           "obs_fit": Y_all[train_idx], "obs_fore": Y_all[val_idx], "true_fore": truth_fore,
           "truth_is_clean": run.get("clean") is not None}
    for name, rhs in (("sindy", sindy_rhs), ("net", net_rhs)):
        fit_status, fit_traj, _ = _rollout(rhs, x0_fit, t_fit)
        fore_status, fore_traj, t_div = _rollout(rhs, x0_fore, t_fore)
        out[name + "_fit"] = fit_traj
        out[name + "_fore"] = fore_traj
        out[name + "_fit_status"] = fit_status
        out[name + "_fore_status"] = fore_status
        train_rmse = state_rmse(fit_traj, Y_all[train_idx]) if fit_status == "ok" else float("nan")
        out[name + "_train_rmse"] = train_rmse
        fore_rmse = state_rmse(fore_traj, truth_fore) if fore_status == "ok" else float("nan")
        out[name + "_forecast_rmse"] = fore_rmse
        err = np.sqrt(np.mean((fore_traj - truth_fore) ** 2, axis=1)) if fore_status == "ok" else None
        out[name + "_error_curve"] = err
        # Flagged when the forecast error grows far beyond the training error, even if it stays finite.
        flagged = bool(np.isfinite(train_rmse) and fore_status == "ok" and
                       fore_rmse > DIVERGENCE_FACTOR * train_rmse)
        out[name + "_diverged"] = bool(flagged or fore_status != "ok")
        if flagged and t_div is None:
            bad = np.flatnonzero(err > DIVERGENCE_FACTOR * train_rmse)
            t_div = float(t_fore[bad[0]]) if bad.size else None
        out[name + "_divergence_time"] = t_div
    return out


def forecast_rmse(model_states, truth_states, t_forecast):
    """State RMSE over the forecast window; t_forecast is accepted for API symmetry and must match the rows."""
    if len(np.asarray(t_forecast)) != np.asarray(model_states).shape[0]:
        raise ValueError("forecast times and rollout rows differ in length")
    return state_rmse(model_states, truth_states)


def refit_noise(system, noise_sd, seed, settings, base_run=None, prev=None):
    """Regenerate built-in data at noise_sd, refit both methods with the same seed, report RMSE changes.

    base_run: a stored run whose config (library, threshold, split) is reused. prev: previous result dict with
    'sindy_forecast_rmse' and 'net_forecast_rmse'. Returns a dict; never raises.
    """
    try:
        from engine.model import Engine
        t, clean, observed = systems.generate_trajectory(system, float(noise_sd), int(seed))
    except Exception as exc:
        return {"message": "Could not regenerate the data: %s" % exc}
    if base_run is None:
        return {"message": "No base run to refit."}
    data = dict(t=t, observed=observed, clean=clean, state_names=base_run["state_names"], source="built-in")
    cfg = dict(system=system, noise_sd=float(noise_sd), seed=int(seed), train_fraction=base_run["train_fraction"],
               poly_degree=base_run["poly_degree"], use_fourier=base_run["use_fourier"],
               threshold=base_run["threshold"], ridge_alpha=base_run["ridge_alpha"],
               derivative_method=base_run["derivative_method"], split_type="time", ensemble_mode="off")
    try:
        run = Engine().fit(data, cfg)
    except Exception as exc:
        return {"message": "Refit failed: %s" % exc}
    run.update(observed_all=observed, t_all=t)
    res = compare_fit(run, dict(hidden_width=settings["hidden_width"], epochs=settings["epochs"], seed=seed))
    if res.get("message"):
        return res
    out = dict(res)
    for name in ("sindy", "net"):
        new = out[name + "_forecast_rmse"]
        old = (prev or {}).get(name + "_forecast_rmse")
        out[name + "_change"] = (new - old) if (old is not None and np.isfinite(new) and np.isfinite(old)) else None
    out["noise_sd"] = float(noise_sd)
    return out
