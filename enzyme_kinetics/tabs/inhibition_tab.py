"""Inhibitor tab: competitive and non-competitive curves, predict-then-reveal."""
import numpy as np
from bokeh.models import ColumnDataSource, Slider, Select, Toggle, Button, Div, DataTable, TableColumn, Span, Legend, LegendItem
from bokeh.plotting import figure
from bokeh.events import Tap
from bokeh.layouts import column

from module_theme import control_panel, tab_layout, draw_points, draw_model, status_div, ok, error, COLORS

TAB = {"id": "inhibition", "title": "Inhibitors", "order": 5}

BASE_VMAX, BASE_KM, KI = 100.0, 10.0, 5.0


def inhibition_tab_layout(engine, storage):
    """Build the inhibitor tab. Returns (layout, actions)."""
    type_sel = Select(title="Inhibitor type", value="competitive",
                      options=["competitive", "non-competitive"])
    conc_s = Slider(title="Inhibitor concentration I (mM)", start=0, end=50, value=5, step=0.5)
    predict = Toggle(label="Predict first (sketch then reveal)", active=False)
    instruction = Div(text="<p><b>To sketch:</b> turn on <i>Predict first</i>, then click on the Inhibited curve plot to place your guesses of v at each [S].</p>")
    sketch_src = ColumnDataSource(dict(S=[], v=[]))
    reveal_btn = Button(label="Reveal true inhibited curve", button_type="warning")
    status = status_div()
    grid = engine.model.curve_grid()
    base_src = ColumnDataSource(dict(x=[], y=[]))
    inh_src = ColumnDataSource(dict(x=[], y=[]))
    true_src = ColumnDataSource(dict(x=[], y=[]))
    sketch_plot_src = ColumnDataSource(dict(x=[], y=[]))
    rec_base_src = ColumnDataSource(dict(x=[], y=[]))
    rec_inh_src = ColumnDataSource(dict(x=[], y=[]))
    p = figure(title="Inhibited curve", x_axis_label="[S] (mM)", y_axis_label="v (mM/min)",
               sizing_mode="stretch_width", height=420, x_axis_type="log")
    base_line = draw_model(p, base_src, "x", "y", "Uninhibited curve")
    base_line.glyph.line_dash = "dashed"
    inh_line = draw_model(p, inh_src, "x", "y", "Inhibited curve")
    tl = draw_model(p, true_src, "x", "y", "True inhibited curve")
    tl.glyph.line_dash = "dashed"
    tl.glyph.line_color = COLORS["truth"]
    # The sketch is drawn as a line and a circle marker; the legend entry shows both, so the learner sees the placed-point look.
    sketch_line = p.line(x="x", y="y", source=sketch_plot_src, line_color=COLORS["train"], line_width=1.5)
    sketch_dots = p.scatter(x="x", y="y", source=sketch_plot_src, size=8, color=COLORS["train"], marker="circle")
    p.add_layout(Legend(items=[LegendItem(label="Your sketch", renderers=[sketch_line, sketch_dots])]), "above")
    pr = figure(title="Double-reciprocal plot", x_axis_label="1/[S] (1/mM)",
                y_axis_label="1/v (1/(mM/min))", sizing_mode="stretch_width", height=360)
    draw_model(pr, rec_base_src, "x", "y", "Uninhibited reciprocal line").glyph.line_dash = "dashed"
    draw_model(pr, rec_inh_src, "x", "y", "Inhibited reciprocal line")
    sketch = {"S": [], "v": []}
    sketch_table = DataTable(
        source=sketch_src, index_position=None, height=160, sizing_mode="stretch_width",
        columns=[TableColumn(field="S", title="[S] (mM)"), TableColumn(field="v", title="Your guess v")])

    def _set_inhibited_visibility():
        # Predict mode hides the answer until the learner reveals it.
        inh_line.visible = not predict.active
        tl.visible = False if predict.active else tl.visible

    def _base_refresh():
        try:
            engine.check_inputs.validate(ki=KI, I=conc_s.value)
        except ValueError as exc:
            status.text = error(str(exc))
            return False
        base_src.data = dict(x=grid, y=engine.model.michaelis_menten(grid, BASE_VMAX, BASE_KM))
        inh = engine.model.inhibited_curve(grid, BASE_VMAX, BASE_KM, KI, type_sel.value, conc_s.value)
        inh_src.data = dict(x=grid, y=inh)
        va, ka = engine.model.apparent_parameters(BASE_VMAX, BASE_KM, KI, type_sel.value, conc_s.value)
        b0, b1 = engine.model.reciprocal_line(BASE_VMAX, BASE_KM)
        i0, i1 = engine.model.reciprocal_line(va, ka)
        xs = 1.0 / grid
        rec_base_src.data = dict(x=xs, y=b0 + b1 * xs)
        rec_inh_src.data = dict(x=xs, y=i0 + i1 * xs)
        _set_inhibited_visibility()
        return True

    def refresh():
        if _base_refresh():
            status.text = ok("Curve updated. Competitive changes Km; non-competitive changes Vmax.")

    def add_sketch_point(S_value, v_value):
        # Validate the list with the new point before keeping it, so a rejected point never stays in the sketch.
        try:
            S_arr, v_arr = engine.check_inputs.validate_sketch(sketch["S"] + [float(S_value)], sketch["v"] + [float(v_value)])
        except ValueError as exc:
            status.text = error(str(exc))
            return
        sketch["S"], sketch["v"] = list(S_arr), list(v_arr)
        sketch_src.data = dict(S=list(S_arr), v=list(v_arr))
        sketch_plot_src.data = dict(x=list(S_arr), y=list(v_arr))

    def on_tap(event):
        # A click on the curve plot adds a sketch point at (S, v) when predicting.
        # Bokeh reports the tap in data units, so the x value is used as it is.
        if not predict.active:
            return
        add_sketch_point(event.x, event.y)

    p.on_event(Tap, on_tap)

    def reveal():
        try:
            S_arr, v_arr = engine.check_inputs.validate_sketch(sketch["S"], sketch["v"])
        except ValueError as exc:
            status.text = error(str(exc))
            return
        true_src.data = dict(x=grid, y=engine.model.inhibited_curve(
            grid, BASE_VMAX, BASE_KM, KI, type_sel.value, conc_s.value))
        tl.visible = True
        inh_line.visible = True
        sketch_plot_src.data = dict(x=list(S_arr), y=list(v_arr))
        status.text = ok("True inhibited curve shown next to your sketch.")

    def on_predict(attr, old, new):
        true_src.data = dict(x=[], y=[])
        _set_inhibited_visibility()
        if new:
            status.text = ok("Sketch on: click the Inhibited curve plot to place your guesses, then reveal.")
        else:
            status.text = ok("Live mode.")

    def on_settings(attr, old, new):
        true_src.data = dict(x=[], y=[])
        refresh()

    type_sel.on_change("value", on_settings)
    conc_s.on_change("value", on_settings)
    predict.on_change("active", on_predict)
    reveal_btn.on_click(reveal)
    refresh()
    panel = control_panel(("Inhibitor", [type_sel, conc_s]),
                          ("Predict", [instruction, predict, reveal_btn]), ("Status", [status]))
    main = column(p, pr, Div(text="<b>Your sketch</b>"), sketch_table, sizing_mode="stretch_width")
    return tab_layout(panel, main, intro="Competitive raises apparent Km; non-competitive lowers apparent Vmax."), {
        "refresh": refresh, "reveal": reveal, "add_sketch_point": add_sketch_point, "on_tap": on_tap}
