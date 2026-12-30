"""Saturation curve tab: drag Vmax and Km and watch the curve."""
import numpy as np
from bokeh.models import ColumnDataSource, Slider, Div, Span, Label
from bokeh.plotting import figure
from bokeh.layouts import column

from module_theme import control_panel, tab_layout, draw_points, draw_model, status_div, ok, COLORS

TAB = {"id": "curve", "title": "Saturation curve", "order": 1}

# Substrate grid extended to about 10^3 mM so the plateau is visible for Km up to 50 mM.
GRID_MAX = 1000.0


def curve_tab_layout(engine, storage):
    """Build the saturation curve tab. Returns (layout, actions)."""
    vmax_s = Slider(title="Vmax (rate units)", start=10, end=200, value=100, step=1)
    km_s = Slider(title="Km (concentration units)", start=1, end=50, value=10, step=0.5)
    status = status_div()
    grid = np.logspace(-2, np.log10(GRID_MAX), 200)
    true_src = ColumnDataSource(dict(x=[], y=[]))
    half_src = ColumnDataSource(dict(x=[], y=[]))
    p = figure(title="Michaelis-Menten curve", x_axis_label="[S] (mM)",
               y_axis_label="v (mM/min)", sizing_mode="stretch_width", height=420, x_axis_type="log")
    line = draw_model(p, true_src, "x", "y", "True curve")
    line.glyph.line_dash = "dashed"
    line.glyph.line_color = COLORS["truth"]
    half = p.scatter(x="x", y="y", source=half_src, size=12, color=COLORS["truth"],
                     legend_label="Half-maximum at Km")
    plateau = Span(location=0, dimension="width", line_color=COLORS["accent"], line_dash="dotted", line_width=2)
    p.add_layout(plateau)
    plateau_label = Label(x=GRID_MAX, y=0, text="Vmax (plateau)", text_color=COLORS["accent"],
                          x_units="data", y_units="data", x_offset=-6, y_offset=6, text_align="right")
    p.add_layout(plateau_label)

    def refresh():
        try:
            engine.check_inputs.validate(vmax=vmax_s.value, km=km_s.value)
        except ValueError as exc:
            status.text = str(exc)
            return
        v = engine.model.michaelis_menten(grid, vmax_s.value, km_s.value)
        true_src.data = dict(x=grid, y=v)
        half_src.data = dict(x=[km_s.value], y=[vmax_s.value / 2.0])
        plateau.location = vmax_s.value
        plateau_label.y = vmax_s.value
        status.text = ok("Plateau is Vmax; the half-maximum point sits at Km.")

    vmax_s.on_change("value", lambda attr, old, new: refresh())
    km_s.on_change("value", lambda attr, old, new: refresh())
    refresh()
    panel = control_panel(("Model", [vmax_s, km_s]), ("Status", [status]))
    info = Div(text="<p>The dashed curve is the true Michaelis-Menten curve. The dotted line marks Vmax.</p>")
    return tab_layout(panel, column(p, info, sizing_mode="stretch_width"), intro="Drag Vmax and Km and watch the curve change."), {"refresh": refresh}
