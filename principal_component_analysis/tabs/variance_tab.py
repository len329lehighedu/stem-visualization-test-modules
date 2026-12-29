"""Variance tab: variance ratio bars with cumulative line and the angle projection."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Slider, Div, Legend, LegendItem
from bokeh.plotting import figure

from module_theme import control_panel, tab_layout, draw_points, status_div, ok, error
from engine import pca
from engine.formatting import equal_variance_note

TAB = {"order": 30, "title": "Variance"}


def variance_tab_layout(engine, storage):
    """Build the Variance tab and return (layout, actions)."""
    angle = Slider(title="Projection angle (degrees, 0 to 180)", start=0, end=180, value=45, step=1)
    kept = Slider(title="Components kept (for the cumulative reading)", start=1, end=2, value=2, step=1)
    status = status_div()
    note = Div(text="")

    ratio_src = ColumnDataSource(dict(component=[], ratio=[], cumulative=[]))
    ratio = figure(title="Variance ratio per component", x_range=[], sizing_mode="stretch_width", height=380,
                   tools="hover,reset")
    bars = ratio.vbar(x="component", top="ratio", width=0.6, source=ratio_src, color="#4477aa")
    line = ratio.line(x="component", y="cumulative", source=ratio_src, line_width=2, color="#cc6677")
    ratio.add_layout(Legend(items=[LegendItem(label="variance ratio", renderers=[bars]),
                                   LegendItem(label="cumulative", renderers=[line])],
                            orientation="horizontal", location="top_left", border_line_color=None), "above")
    ratio.yaxis.axis_label = "variance ratio (0 to 1)"
    ratio.xaxis.axis_label = "component"

    proj_src = ColumnDataSource(dict(x=[], y=[], label=[]))
    axis_src = ColumnDataSource(dict(x=[], y=[]))
    sweep_src = ColumnDataSource(dict(angle=[], captured=[]))
    proj = figure(title="Row scores and projection axis", sizing_mode="stretch_width", height=380, tools="pan,wheel_zoom,reset")
    draw_points(proj, proj_src, "x", "y", "rows")
    proj.line(x="x", y="y", source=axis_src, line_width=2, color="#117733")
    sweep = figure(title="Captured variance against angle", sizing_mode="stretch_width", height=380, tools="hover,reset")
    sweep.line(x="angle", y="captured", source=sweep_src, line_width=2, color="#4477aa")
    sweep.xaxis.axis_label = "angle (degrees)"
    sweep.yaxis.axis_label = "captured variance"

    def refresh():
        run = storage.get("fit")
        if run is None:
            status.text = error("Run an analysis on the Data tab first.")
            ratio_src.data = dict(component=[], ratio=[], cumulative=[])
            return
        p = run["p"]
        kept.end = max(1, p)
        kept.value = min(max(1, kept.value), p)
        labels = [str(i) for i in range(1, p + 1)]
        ratio.x_range.factors = labels
        cum = np.cumsum(run["ratios"])
        ratio_src.data = dict(component=labels, ratio=[float(v) for v in run["ratios"]],
                              cumulative=[float(v) for v in cum])
        cx, cy = 1, 2 if p >= 2 else 1
        pr = pca.project(run, angle.value, cx, cy)
        S2 = run["scores"][:, [cx - 1, cy - 1]]
        proj_src.data = dict(x=S2[:, 0], y=S2[:, 1], label=["row"] * len(S2))
        u = pr["axis"] * max(np.max(np.abs(S2)), 1e-9)
        axis_src.data = dict(x=[-u[0], u[0]], y=[-u[1], u[1]])
        sweep_src.data = dict(angle=pr["sweep_angles"], captured=pr["sweep"])
        proj.title.text = f"Projection at {angle.value:.0f} degrees: captured variance {pr['captured']:.4f}"
        n = equal_variance_note(run["eigenvalues"])
        note.text = n or ""
        status.text = ok("Projection updated.")

    angle.on_change("value", lambda attr, old, new: refresh())
    kept.on_change("value", lambda attr, old, new: refresh())
    refresh()

    panel = control_panel(("Projection", [angle, kept]), ("Status", [status]))
    main = column(note, ratio, row(proj, sweep, sizing_mode="stretch_width"), sizing_mode="stretch_width")
    layout = tab_layout(panel, main, intro="See how much each component keeps, and how the cumulative line grows. Rotate a projection axis to see which direction captures the most spread.")
    return layout, {"refresh": refresh}
