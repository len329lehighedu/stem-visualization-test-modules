"""NN vs SINDy tab: fit a small network and SINDy on the same training window and compare forecasts."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Div, Select, Slider, TextInput
from bokeh.plotting import figure

from engine import nn_compare, systems
from tabs.controls_state import run_options, is_upload

TAB = {"title": "NN vs SINDy"}
CONTROL_WIDTH = 340
MAIN_HEIGHT = 340
DIAG_HEIGHT = 240
PREDICT_CHOICES = [("none", "none yet"), ("SINDy", "SINDy"), ("network", "network"), ("about equal", "about equal")]
DEFAULT_RUN_ID = "builtin_van_der_pol"


def _parse_seed(text):
    """Seed text as an integer in 0..9999; raises ValueError with a readable message."""
    s = int(str(text).strip())
    if s < nn_compare.SEED_MIN or s > nn_compare.SEED_MAX:
        raise ValueError("seed must be an integer between 0 and 9999")
    return s


def _default_run():
    """A built-in Van der Pol run fitted on the default settings, so the tab has data before any Train run."""
    from engine.model import Engine
    t, clean, observed = systems.generate_trajectory("van_der_pol", 0.02, 0)
    data = dict(t=t, observed=observed, clean=clean, state_names=systems.SYSTEMS["van_der_pol"]["names"],
                source="built-in")
    cfg = dict(system="van_der_pol", noise_sd=0.02, seed=0, train_fraction=0.7, poly_degree=3,
               use_fourier=False, threshold=0.1, ridge_alpha=1e-6, derivative_method="central",
               split_type="time", block_length=20, ensemble_mode="off")
    run = Engine().fit(data, cfg)
    run.update(run_id=DEFAULT_RUN_ID, t_all=np.asarray(t, dtype=float),
               observed_all=np.asarray(observed, dtype=float))
    return run


def nn_compare_tab_layout(engine, storage):
    """Build the NN vs SINDy tab. Returns (layout, actions) with 'run_compare' and 'refresh'."""
    if DEFAULT_RUN_ID not in storage["runs"]:
        try:
            default = _default_run()
            storage["runs"][DEFAULT_RUN_ID] = default
            storage["order"].insert(0, DEFAULT_RUN_ID)
        except Exception:
            pass
    run_select = Select(title="Train-tab run", value="", options=[], width=CONTROL_WIDTH)
    guess = Select(title="Your guess: which model extrapolates better?", value="none",
                   options=PREDICT_CHOICES, width=CONTROL_WIDTH)
    width = Slider(start=nn_compare.WIDTH_MIN, end=nn_compare.WIDTH_MAX, value=16, step=1,
                   title="Network width (neurons per hidden layer)", width=CONTROL_WIDTH)
    epochs = Slider(start=nn_compare.EPOCHS_MIN, end=nn_compare.EPOCHS_MAX, value=800, step=50,
                    title="Training length (epochs)", width=CONTROL_WIDTH)
    noise = Slider(start=0.0, end=0.2, value=0.02, step=0.005,
                   title="Measurement noise (not for uploads)", width=CONTROL_WIDTH)
    seed = TextInput(title="Seed (integer 0 to 9999)", value="0", width=CONTROL_WIDTH)
    run_btn = Button(label="Fit both and forecast", button_type="primary", width=CONTROL_WIDTH)
    refit_btn = Button(label="Refit both at this noise level", width=CONTROL_WIDTH)
    summary = Div(text="Press Fit both and forecast.", sizing_mode="stretch_width")
    message = Div(text="", sizing_mode="stretch_width")

    fit_src = ColumnDataSource(data=dict(t=[], obs=[], sindy=[], net=[], true=[]))
    fit_plot = figure(title="Fit on the training window", height=MAIN_HEIGHT, sizing_mode="stretch_width",
                      x_axis_label="time (s)", y_axis_label="state value")
    fit_plot.scatter("t", "obs", source=fit_src, color="#1f77b4", size=5, legend_label="training data")
    fit_plot.line("t", "sindy", source=fit_src, color="#2ca02c", legend_label="SINDy fit")
    fit_plot.line("t", "net", source=fit_src, color="#c2185b", legend_label="network fit")
    # Legend sits above the plot, outside the data area, so it never hides training points.
    fit_plot.legend.location = "top_left"
    fit_plot.add_layout(fit_plot.legend[0], "above")
    fit_plot.legend.orientation = "horizontal"

    fore_src = ColumnDataSource(data=dict(t=[], true=[], sindy=[], net=[]))
    fore_plot = figure(title="Forecast beyond the training window", height=MAIN_HEIGHT,
                       sizing_mode="stretch_width", x_axis_label="time (s)", y_axis_label="state value")
    fore_plot.line("t", "true", source=fore_src, color="#2c3e50", line_dash="dashed", legend_label="true trajectory")
    fore_plot.line("t", "sindy", source=fore_src, color="#2ca02c", legend_label="SINDy forecast")
    fore_plot.line("t", "net", source=fore_src, color="#c2185b", legend_label="network forecast")
    # Legend above the plot, so it no longer covers the end of the curves where drift is judged.
    fore_plot.legend.location = "top_left"
    fore_plot.add_layout(fore_plot.legend[0], "above")
    fore_plot.legend.orientation = "horizontal"

    err_src = ColumnDataSource(data=dict(t=[], sindy=[], net=[]))
    err_plot = figure(title="Error versus time after the window ends", height=DIAG_HEIGHT,
                      sizing_mode="stretch_width", x_axis_label="time (s)", y_axis_label="error (RMSE over state)",
                      y_axis_type="log")
    err_plot.line("t", "sindy", source=err_src, color="#2ca02c", legend_label="SINDy error")
    err_plot.line("t", "net", source=err_src, color="#c2185b", legend_label="network error")
    # Legend above the plot, clear of the curves.
    err_plot.legend.location = "top_left"
    err_plot.add_layout(err_plot.legend[0], "above")
    err_plot.legend.orientation = "horizontal"

    loss_src = ColumnDataSource(data=dict(epoch=[], loss=[]))
    loss_plot = figure(title="Network training loss", height=DIAG_HEIGHT, sizing_mode="stretch_width",
                       x_axis_label="epoch", y_axis_label="training loss (MSE)", y_axis_type="log")
    loss_plot.line("epoch", "loss", source=loss_src, color="#c2185b", legend_label="network training loss")
    loss_plot.legend.location = "top_right"
    loss_plot.add_layout(loss_plot.legend[0], "above")
    loss_plot.legend.orientation = "horizontal"

    state = {"last": None, "settings": None}

    def update_options():
        """Refresh run choices from storage; keep the default built-in run when no Train run exists."""
        opts = run_options(storage)
        if not opts:
            opts = [(DEFAULT_RUN_ID, "%s  built-in Van der Pol" % DEFAULT_RUN_ID)] if DEFAULT_RUN_ID in storage["runs"] else []
        run_select.options = opts if opts else [("", "no runs yet")]
        if run_select.value not in [v for v, _ in opts]:
            run_select.value = opts[0][0] if opts else ""
        base = storage["runs"].get(run_select.value)
        noise.disabled = base is not None and is_upload(base)
        if base is not None and state["last"] is None:
            draw_default(base)

    def _settings_text():
        return "width %d, epochs %d, seed %s, noise %.3f" % (width.value, epochs.value, seed.value, noise.value)

    def _stale():
        """Say when the settings moved since the last result."""
        if state["settings"] is not None and state["settings"] != _settings_text():
            message.text = "Settings changed since the last run: the result is from the old settings."

    def _no_train_note():
        """Say so when only the built-in default run exists, so the learner knows it is not their own run."""
        if any(r != DEFAULT_RUN_ID for r in storage["order"]):
            return ""
        return ("<b>No Train-tab run yet.</b> Using the built-in Van der Pol example until you fit a model "
                "on the Train tab. ")

    def _clear(text):
        message.text = text

    def draw_default(base):
        """Draw the training data of the chosen run before any model is fitted."""
        if "observed_all" not in base:
            return
        t_all = np.asarray(base["t_all"], dtype=float)
        obs = np.asarray(base["observed_all"], dtype=float)
        tr = np.asarray(base["split_info"]["train_idx"], dtype=int)
        fit_src.data = dict(t=t_all[tr], obs=obs[tr, 0], sindy=np.full(tr.size, np.nan),
                            net=np.full(tr.size, np.nan), true=obs[tr, 0])
        loss_src.data = dict(epoch=[], loss=[])
        summary.text = "Press Fit both and forecast to fit both models on this run."

    def run_compare():
        """Fit both models on the selected run's training window and forecast; fills all plots and the status."""
        base = storage["runs"].get(run_select.value)
        if base is None:
            _clear("<b>No Train-tab run selected.</b> Fit a model on the Train tab first.")
            return
        try:
            s = _parse_seed(seed.value)
        except ValueError as exc:
            _clear("<b>Invalid seed:</b> " + str(exc))
            return
        if "observed_all" not in base:
            _clear("<b>Run data missing.</b> Refit the run on the Train tab.")
            return
        res = nn_compare.compare_fit(base, dict(hidden_width=int(width.value),
                                                epochs=int(epochs.value), seed=s))
        if res.get("message"):
            _clear("<b>Not run:</b> " + res["message"])
            return
        _show(res, base)
        state["last"], state["settings"] = res, _settings_text()
        split_note = res.get("split_note") or ""
        message.text = (_no_train_note() + (split_note + " " if split_note else "")
                        + "Result shown. Read the forecast and error plots before the summary.")

    def _show(res, base):
        fit_src.data = dict(t=res["t_fit"], obs=res["obs_fit"][:, 0],
                            sindy=_col(res["sindy_fit"], res["t_fit"]), net=_col(res["net_fit"], res["t_fit"]),
                            true=res["obs_fit"][:, 0])
        t = res["t_fore"]
        fore_src.data = dict(t=t, true=res["true_fore"][:, 0], sindy=_col(res["sindy_fore"], t),
                             net=_col(res["net_fore"], t))
        err_src.data = dict(t=t, sindy=_nan_or(res["sindy_error_curve"], len(t)),
                            net=_nan_or(res["net_error_curve"], len(t)))
        loss_src.data = dict(epoch=np.arange(1, len(res["loss"]) + 1), loss=res["loss"])
        summary.text = _summary_text(res, base)
        status_line = "Fitted both models on %s." % base["run_id"]
        message.text = status_line

    def _col(traj, t):
        if traj is None:
            return np.full(len(t), np.nan)
        return traj[:, 0]

    def _nan_or(arr, n):
        """A diverged model has no error curve: NaN over the whole time column keeps the columns equal length."""
        return np.full(n, np.nan) if arr is None else np.asarray(arr, dtype=float)

    def _summary_text(res, base):
        rows = ["<table><tr><th>model</th><th>training RMSE</th><th>forecast RMSE</th><th>diverged</th></tr>"]
        for name, label in (("sindy", "SINDy"), ("net", "network")):
            dt = res[name + "_divergence_time"]
            div = ("yes at t=%.3g" % dt if dt is not None else "yes") if res[name + "_diverged"] else "not diverged within horizon"
            rows.append("<tr><td>%s</td><td>%.4g</td><td>%.4g</td><td>%s</td></tr>"
                        % (label, res[name + "_train_rmse"], res[name + "_forecast_rmse"], div))
        rows.append("</table>")
        if guess.value != "none":
            rows.append("<p>Your guess: <b>%s</b>. Measured: %s.</p>" % (guess.value, _better(res)))
        return "".join(rows)

    def _better(res):
        a, b = res["sindy_forecast_rmse"], res["net_forecast_rmse"]
        if not (np.isfinite(a) and np.isfinite(b)):
            return "one forecast diverged"
        if abs(a - b) <= 0.1 * max(a, b):
            return "about equal"
        return "SINDy" if a < b else "network"

    def run_noise_refit():
        """Refit both models at the chosen noise level and report the change in forecast RMSE."""
        base = storage["runs"].get(run_select.value)
        if base is None or is_upload(base):
            _clear("<b>Noise refit needs a built-in run.</b>")
            return
        if state["last"] is None:
            _clear("<b>Run Fit both first.</b> The refit reports change against that result.")
            return
        try:
            s = _parse_seed(seed.value)
        except ValueError as exc:
            _clear("<b>Invalid seed:</b> " + str(exc))
            return
        res = nn_compare.refit_noise(base["system"], float(noise.value), s,
                                     dict(hidden_width=int(width.value), epochs=int(epochs.value)),
                                     base_run=base, prev=state["last"])
        if res.get("message"):
            _clear("<b>Refit not run:</b> " + res["message"])
            return
        _show(res, base)
        state["last"], state["settings"] = res, _settings_text()
        summary.text += ("<p>Change against the previous result: SINDy %s, network %s.</p>"
                         % (_fmt(res["sindy_change"]), _fmt(res["net_change"])))
        message.text = "Refit at noise %.3f." % noise.value

    def _fmt(v):
        return "n/a" if v is None else "%+.4g" % v

    def on_settings(attr, old, new):
        _stale()

    for widget in (width, epochs, noise, seed):
        widget.on_change("value", on_settings)
    run_select.on_change("value", lambda attr, old, new: update_options())
    run_btn.on_click(run_compare)
    refit_btn.on_click(run_noise_refit)
    update_options()

    controls = column(run_select, guess, width, epochs, noise, seed, run_btn, refit_btn, message,
                      width=CONTROL_WIDTH + 20)
    # Error-versus-time plot takes the full width below the fit and forecast plots.
    layout = column(row(controls, fit_plot, sizing_mode="stretch_width", spacing=20),
                    row(fore_plot, sizing_mode="stretch_width", spacing=20),
                    row(err_plot, sizing_mode="stretch_width"),
                    row(loss_plot, sizing_mode="stretch_width"),
                    summary, sizing_mode="stretch_width")
    return layout, {"run_compare": run_compare, "refit_noise": run_noise_refit, "refresh": update_options}
