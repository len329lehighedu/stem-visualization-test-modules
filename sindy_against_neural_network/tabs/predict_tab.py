"""Predict tab: forecast from a user-set initial condition and horizon; show drift against truth or data."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Div, Select, Slider, TextInput
from bokeh.plotting import figure

from engine import systems
from engine.metrics import forecast_error
from tabs.controls_state import (run_options, has_truth, start_point, is_measured_start, start_text,
                                 run_text)
from tabs.state_plot import StateLines

CONTROL_WIDTH = 360
MAIN_HEIGHT = 420
DIAG_HEIGHT = 240
N_STEPS = 1000
NO_RUN = "<b>No fitted run selected.</b> Fit a model on the Train tab first."


def _parse_ic(text, names):
    """Parse a comma-separated initial condition with one finite number per state."""
    parts = [p for p in str(text).replace(";", ",").split(",") if p.strip() != ""]
    wanted = "enter %d comma-separated numbers (%s)" % (len(names), ", ".join(names))
    try:
        x0 = np.array([float(p) for p in parts], dtype=float)
    except ValueError:
        raise ValueError(wanted) from None
    if x0.size != len(names) or not np.all(np.isfinite(x0)):
        raise ValueError(wanted)
    return x0


def predict_tab_layout(engine, storage):
    """Build the Predict tab. Returns (layout, actions) with 'forecast' and 'refresh' no-argument functions."""
    run_select = Select(title="Fitted run", value="", options=[], width=CONTROL_WIDTH)
    ic_box = TextInput(title="Initial condition (comma-separated)", value="2.0, 0.0", width=CONTROL_WIDTH)
    horizon = Slider(start=1.0, end=40.0, value=10.0, step=0.5, title="Horizon (time units)",
                     width=CONTROL_WIDTH)
    forecast_btn = Button(label="Forecast", button_type="primary", width=CONTROL_WIDTH)
    msg = Div(text="Set the starting point and horizon, then press Forecast.", width=CONTROL_WIDTH)

    fc_plot = figure(title="Forecast", height=MAIN_HEIGHT, sizing_mode="stretch_width",
                     x_axis_label="time since the start", y_axis_label="state value")
    lines = StateLines(fc_plot, "forecast")

    err_src = ColumnDataSource(data=dict(t=[], err=[]))
    err_plot = figure(title="Absolute error (log scale)", height=DIAG_HEIGHT,
                      sizing_mode="stretch_width", x_axis_label="time since the start",
                      y_axis_label="absolute error", y_axis_type="log")
    err_plot.line("t", "err", source=err_src, color="#d62728")

    def update_options():
        """Refresh run choices from storage (called on tab activation)."""
        opts = run_options(storage)
        run_select.options = opts if opts else [("", "no runs yet")]
        if run_select.value not in [v for v, _ in opts]:
            run_select.value = opts[0][0] if opts else ""

    def _clear(why, text):
        """Take the last forecast away, so that no curve is left that belongs to something else."""
        lines.clear("Forecast: " + why)
        err_src.data = dict(t=[], err=[])
        msg.text = text

    def _show_error(t, ref, pred):
        """Draw the mean absolute error; it is zero at the start, which a log axis cannot show."""
        err = np.maximum(forecast_error(ref, pred).mean(axis=1), 1e-12)
        err_src.data = dict(t=t[1:], err=err[1:])

    def forecast():
        """Forecast with the selected run, replace every output, compare where there is something to compare."""
        run = storage["runs"].get(run_select.value)
        if run is None:
            _clear("no run selected", NO_RUN)
            return
        names = run["state_names"]
        try:
            x0 = _parse_ic(ic_box.value, names)
        except ValueError as exc:
            _clear("the initial condition does not fit " + run["run_id"],
                   "<b>Invalid initial condition:</b> " + str(exc))
            return
        T = float(horizon.value)
        t = np.linspace(0.0, T, N_STEPS)
        measured = not has_truth(run) and is_measured_start(run, x0)
        if measured:
            x0 = start_point(run)  # the box shows it rounded
            # Forecast at the measurements' own times too, so the error needs no interpolated forecast.
            t_obs = np.asarray(run["t_val"], dtype=float) - run["t_val"][0]
            n_obs = int(np.sum(t_obs <= T))
            t = np.union1d(t, t_obs[:n_obs])
        status, pred = engine.simulate(run, x0, t)
        if status != "ok":
            _clear("%s %s over this horizon" % (run["run_id"], status),
                   "<b>Forecast %s.</b> %s did not stay finite over this horizon. Try a shorter one or "
                   "another start." % (status, run["run_id"]))
            return
        title = "Forecast: " + run_text(run, x0)
        if has_truth(run):
            ref = systems.integrate_clean(run["system"], x0, t)
            lines.show(title, names, t, pred, ref, "truth")
            _show_error(t, ref, pred)
            msg.text = ("Forecast from the given start over %.1f time units. Look for the point where the "
                        "two curves separate: that is the drift point." % T)
        elif measured:
            obs = np.asarray(run["observed_val"], dtype=float)
            ref = np.column_stack([np.interp(t, t_obs, obs[:, k], right=np.nan) for k in range(len(names))])
            lines.show(title, names, t, pred, ref, "data")
            _show_error(t_obs[:n_obs], obs[:n_obs], pred[np.searchsorted(t, t_obs[:n_obs])])
            msg.text = ("Forecast from the first held-out measurement, against the held-out data. The data "
                        "covers %.4g time units; beyond that there is nothing to compare with." % t_obs[-1])
        else:
            lines.show(title, names, t, pred)
            err_src.data = dict(t=[], err=[])
            msg.text = ("Uploaded data has no true system, and this start was not measured, so there is nothing "
                        "to compare with. The first held-out measurement is (%s)." % start_text(start_point(run)))

    def on_select_change(attr, old, new):
        """Another run: its own start, and its forecast in place of the last one."""
        run = storage["runs"].get(new)
        if run is not None:
            ic_box.value = start_text(start_point(run))
        forecast()

    run_select.on_change("value", on_select_change)
    forecast_btn.on_click(lambda: forecast())
    update_options()

    controls = column(run_select, ic_box, horizon, forecast_btn, msg, width=CONTROL_WIDTH + 20)
    layout = column(row(controls, fc_plot, sizing_mode="stretch_width", spacing=20),
                    row(err_plot, sizing_mode="stretch_width"),
                    sizing_mode="stretch_width")
    return layout, {"forecast": forecast, "refresh": update_options}
