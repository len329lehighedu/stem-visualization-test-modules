"""Test tab: draw random posterior curves and check the fit against the truth."""
import numpy as np
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, Button, Toggle, Slider
from bokeh.plotting import figure

from module_theme import control_panel, tab_layout, draw_points, draw_model, status_div, ok, error, COLORS
from engine import gp, simulate
from tabs._common import get_session, error_text, ok_text, band_data

TAB = {"title": "Test", "order": 3}
DEFAULT_LENGTH_TEST = 30.0


def test_tab_layout(engine, storage):
    """Build the Test tab; returns (layout, actions)."""
    session = get_session(engine, storage)
    storage.setdefault("length_scale", DEFAULT_LENGTH_TEST)
    storage.setdefault("noise_sd", 0.1)
    n_draws = Slider(title="Number of random curves", start=1, end=20, value=5, step=1)
    draw_btn = Button(label="Draw random curves", button_type="primary")
    reveal = Toggle(label="Reveal hidden true curve", active=False)
    status = status_div()
    storage.setdefault("draw_count", 0)

    band_src = ColumnDataSource(dict(x=[], lower=[], upper=[]))
    mean_src = ColumnDataSource(dict(x=[], mean=[]))
    curves_src = ColumnDataSource(dict(xs=[], ys=[]))
    true_src = ColumnDataSource(dict(x=[], y=[]))
    err_src = ColumnDataSource(dict(x=[], y=[]))
    ref_src = ColumnDataSource(dict(x=[], y=[]))
    ref_low_src = ColumnDataSource(dict(x=[], y=[]))
    points_src = ColumnDataSource(dict(x=[], y=[]))

    p = figure(title="Random posterior curves", x_axis_label="Temperature (K)",
               y_axis_label="Rate (arbitrary units)", x_range=(260, 420), height=420)
    p.varea(x="x", y1="lower", y2="upper", source=band_src, fill_color=COLORS["train"],
            fill_alpha=0.25, legend_label="95% band")
    p.multi_line(xs="xs", ys="ys", source=curves_src, line_color=COLORS["prediction"],
                 line_alpha=0.6, legend_label="Random posterior curves")
    draw_model(p, mean_src, "x", "mean", "Posterior mean")
    true_line = p.line(x="x", y="y", source=true_src, line_color="#222", line_dash="dashed",
                       legend_label="Hidden true curve")
    draw_points(p, points_src, "x", "y", "Measurements")
    true_line.visible = False

    q = figure(title="Posterior mean minus truth, in rate units", x_axis_label="Temperature (K)",
               y_axis_label="Error (rate units)", x_range=(260, 420), height=300)
    q.line(x="x", y="y", source=err_src, line_width=2, legend_label="mean minus truth")
    q.line(x="x", y="y", source=ref_src, line_dash="dashed", line_color="#888",
           legend_label="plus 2 band sd")
    q.line(x="x", y="y", source=ref_low_src, line_dash="dashed", line_color="#888",
           legend_label="minus 2 band sd")

    def refresh():
        """Recompute the band, mean, measurements and truth error from the session."""
        try:
            fit = session.fit(storage["length_scale"], storage["noise_sd"])
        except ValueError as exc:
            status.text = error_text(str(exc))
            return
        grid = fit["temperature"]
        band_src.data = band_data(fit)
        mean_src.data = dict(x=grid, mean=fit["mean"])
        points_src.data = dict(x=session.temps, y=session.rates)
        truth = simulate.true_rate(grid)
        true_src.data = dict(x=grid, y=truth)
        err_src.data = dict(x=grid, y=fit["mean"] - truth)
        band_half = 2.0 * fit["sd"]
        ref_src.data = dict(x=grid, y=band_half)
        ref_low_src.data = dict(x=grid, y=-band_half)
        status.text = ok_text("Test tab updated.")

    def draw():
        """Draw random curves; the seed changes per click but is reproducible."""
        storage["draw_count"] = storage.get("draw_count", 0) + 1
        try:
            curves = session.draw(int(n_draws.value), 42 + storage["draw_count"],
                                  storage["length_scale"], storage["noise_sd"])
        except ValueError as exc:
            status.text = error_text(str(exc))
            return
        grid = gp.grid_temps()
        curves_src.data = dict(xs=[grid] * curves.shape[0], ys=[row for row in curves])
        status.text = ok_text(f"Drew {curves.shape[0]} random curves.")

    def toggle_truth(attr, old, new):
        """Show or hide the hidden true curve."""
        true_line.visible = bool(new)

    draw_btn.on_click(draw)
    reveal.on_change("active", toggle_truth)
    storage.setdefault("on_measure", []).append(refresh)
    refresh()

    panel = control_panel(
        ("Samples", [n_draws, draw_btn, reveal]),
        ("Status", [status]),
    )
    layout = tab_layout(panel, column(p, q, sizing_mode="stretch_width"),
                        intro="Random curves are plausible rates that agree with the data; the band summarises them.")
    actions = {"draw": draw, "refresh": refresh}
    return layout, actions
