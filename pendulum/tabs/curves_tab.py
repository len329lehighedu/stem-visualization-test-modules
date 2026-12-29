"""Curves tab: true period versus the flat small-angle period, error versus angle, find the limit."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Div, Slider, Button
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, section_label, status_div, ok, error
from plot_colors import SERIES

TAB = {"title": "Curves", "order": 2}

INTRO = ("See how the true period grows with angle while the formula stays flat, and where "
         "the error crosses 1%. Use the tolerance to find the largest acceptable angle.")
REFERENCE_LENGTH = 1.0


def curves_tab_layout(engine, storage):
    """Build the Curves tab; returns (layout, actions)."""
    tol = Slider(start=0.1, end=20.0, value=1.0, step=0.1, title="Error tolerance (%)",
                 width=CONTROL_WIDTH)
    limit_button = Button(label="Find the limit", button_type="primary", width=CONTROL_WIDTH)
    status = status_div()
    intro = Div(text=f"<p>{INTRO}</p>", width=CONTROL_WIDTH)

    angles = engine.angle_grid()
    true_vals = np.array([engine.true_period(REFERENCE_LENGTH, float(a)) for a in angles])
    small_val = engine.small_angle_period(REFERENCE_LENGTH)
    errors = np.array([engine.percent_error(REFERENCE_LENGTH, float(a)) for a in angles])

    period_src = ColumnDataSource(data={"angle": angles, "true": true_vals,
                                        "small": np.full_like(angles, small_val)})
    error_src = ColumnDataSource(data={"angle": angles, "error": errors})
    marker_src = ColumnDataSource(data={"angle": angles,
                                        "tol_line": np.full_like(angles, -tol.value)})
    limit_src = ColumnDataSource(data={"tolerance": [tol.value], "angle": [0.0]})

    p_period = figure(height=MAIN_HEIGHT, title="Period versus starting angle",
                      toolbar_location=None, sizing_mode="stretch_width")
    p_period.line("angle", "true", source=period_src, line_width=2, color=SERIES["true"],
                  legend_label="true T")
    p_period.line("angle", "small", source=period_src, line_width=2, color=SERIES["small"],
                  line_dash="dashed", legend_label="small-angle T0 (flat)")
    p_period.xaxis.axis_label = "starting angle \u03b80 (degrees)"
    p_period.yaxis.axis_label = "period (s)"
    p_period.legend.location = "top_left"

    p_error = figure(height=DIAGNOSTIC_HEIGHT, title="Error versus starting angle",
                     toolbar_location=None, sizing_mode="stretch_width")
    p_error.line("angle", "error", source=error_src, line_width=2, color=SERIES["error"],
                 legend_label="error")
    p_error.line("angle", "tol_line", source=marker_src, line_width=1, color=SERIES["marker"],
                 line_dash="dotted", legend_label="tolerance marker")
    p_error.xaxis.axis_label = "starting angle \u03b80 (degrees)"
    p_error.yaxis.axis_label = "error (%)"
    p_error.legend.location = "bottom_left"

    p_limit = figure(height=DIAGNOSTIC_HEIGHT, title="Largest angle within tolerance",
                     toolbar_location=None, sizing_mode="stretch_width")
    p_limit.scatter("tolerance", "angle", source=limit_src, size=10, color=SERIES["true"],
                    legend_label="limit angle")
    p_limit.xaxis.axis_label = "tolerance (%)"
    p_limit.yaxis.axis_label = "largest angle (degrees)"

    def _set_marker():
        marker_src.data = {"angle": angles,
                           "tol_line": np.full_like(angles, -tol.value)}

    def find_limit():
        try:
            tol_value = engine.validate_tolerance(tol.value)
            angle_limit = engine.limit_angle(tol_value)
            limit_src.data = {"tolerance": [tol_value], "angle": [angle_limit]}
            status.text = ok(f"Largest angle within {tol_value:.1f}%: {angle_limit:.1f} degrees.")
        except ValueError as exc:
            status.text = error(str(exc))

    def refresh():
        _set_marker()

    def on_tol(attr, old, new):
        _set_marker()

    tol.on_change("value", on_tol)
    limit_button.on_click(find_limit)

    layout = row(
        column(intro, tol, limit_button, status, width=CONTROL_WIDTH + 20),
        column(p_period, section_label("Diagnostics"), p_error, p_limit,
               sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    find_limit()
    return layout, {"find_limit": find_limit, "refresh": refresh}
