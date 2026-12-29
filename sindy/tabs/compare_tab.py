"""Compare tab: estimated versus true derivatives and the relative derivative error."""
import numpy as np
from bokeh.models import ColumnDataSource, Slider
from bokeh.plotting import figure

from engine.derivatives import estimate_derivatives, relative_derivative_error
from module_theme import control_panel, draw_model, draw_points, ok, status_div, tab_layout

TAB = {"id": "compare", "title": "Compare", "order": 3}


def compare_tab_layout(engine, storage):
    """Build the Compare tab; returns (layout, actions)."""
    smoothing = Slider(title="Smoothing window (samples)", start=5, end=101, value=15, step=2)
    status = status_div()
    est_src = ColumnDataSource(dict(x=[], y=[]))
    true_src = ColumnDataSource(dict(x=[], y=[]))
    err_src = ColumnDataSource(dict(x=[], y=[]))

    p_deriv = figure(title="Estimated versus true derivative (first state)",
                     x_axis_label="time (s)", y_axis_label="derivative value", sizing_mode="stretch_width", height=360)
    draw_points(p_deriv, est_src, "x", "y", "estimated")
    draw_model(p_deriv, true_src, "x", "y", "true")

    p_err = figure(title="Relative derivative error", x_axis_label="time (s)",
                   y_axis_label="relative error", y_axis_type="log", sizing_mode="stretch_width", height=260)
    p_err.line("x", "y", source=err_src, line_width=2, legend_label="relative error")

    def refresh():
        data = storage.get("data")
        if data is None:
            status.text = ok("Load data on the Data tab first.")
            return
        t, states = data["t"], data["states"]
        est = estimate_derivatives(states, t, smoothing.value)
        if data["true_derivatives"] is not None:
            truth = data["true_derivatives"]
        else:
            truth = estimate_derivatives(data["states"], t, 5)
            status.text = ok("Uploaded data: the smoothed estimate stands in for the truth.")
        est_src.data = dict(x=t.tolist(), y=est[:, 0].tolist())
        true_src.data = dict(x=t.tolist(), y=truth[:, 0].tolist())
        rel = relative_derivative_error(est, truth)
        err_src.data = dict(x=t.tolist(), y=np.maximum(rel, 1e-12).tolist())
        if data["true_derivatives"] is not None:
            status.text = ok("Compared with the true derivative from the known law.")

    smoothing.on_change("value", lambda attr, old, new: refresh())
    refresh()
    panel = control_panel(("1 Derivatives", [smoothing, status]))
    layout = tab_layout(panel, p_deriv, p_err,
                        intro="Check the derivatives the fit used against the true ones. Smoothing bends them.")
    return layout, {"refresh": refresh}
