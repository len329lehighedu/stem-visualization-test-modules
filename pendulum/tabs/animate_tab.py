"""Animate tab: the true and small-angle pendulums swinging from the same start, on demand."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Div, Slider, Button
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, status_div, ok, error
from plot_colors import SERIES

TAB = {"title": "Animate", "order": 3}

INTRO = ("Two pendulums start from the same angle, one following the true equation and one "
         "the small-angle model. Watch them drift apart as the angle grows.")


def animate_tab_layout(engine, storage):
    """Build the Animate tab; returns (layout, actions)."""
    angle = Slider(start=1, end=170, value=120, step=1,
                   title="Starting angle \u03b80 (degrees)", width=CONTROL_WIDTH)
    length = Slider(start=0.1, end=10.0, value=1.0, step=0.1, title="Length L (m)",
                    width=CONTROL_WIDTH)
    button = Button(label="Animate", button_type="primary", width=CONTROL_WIDTH)
    status = status_div()
    intro = Div(text=f"<p>{INTRO}</p>", width=CONTROL_WIDTH)

    trace_src = ColumnDataSource(data={"t": [], "true": [], "small": []})
    p = figure(height=MAIN_HEIGHT, title="Swing of the two pendulums", toolbar_location=None,
               sizing_mode="stretch_width")
    p.line("t", "true", source=trace_src, line_width=2, color=SERIES["true"],
           legend_label="true pendulum")
    p.line("t", "small", source=trace_src, line_width=2, color=SERIES["small"],
           line_dash="dashed", legend_label="small-angle pendulum")
    p.xaxis.axis_label = "time (s)"
    p.yaxis.axis_label = "angle \u03b8 (degrees)"
    p.legend.location = "top_right"

    def animate():
        try:
            length_m = engine.validate_length(length.value)
            theta = engine.validate_angle(angle.value)
            t, th_true, th_small = engine.animate_trajectories(length_m, theta, 3.0)
            t, th_true, th_small = engine.downsample(t, th_true, th_small, max_points=5000)
            if not (np.all(np.isfinite(th_true)) and np.all(np.isfinite(th_small))):
                raise ValueError("Animation produced non-finite values; try other inputs.")
            trace_src.data = {"t": t, "true": th_true, "small": th_small}
            status.text = ok(f"Showing 3 periods at theta0 = {theta:.0f} degrees.")
        except ValueError as exc:
            status.text = error(str(exc))

    def refresh():
        pass

    button.on_click(animate)

    layout = row(
        column(intro, angle, length, button, status, width=CONTROL_WIDTH + 20),
        column(p, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    return layout, {"animate": animate, "refresh": refresh}
