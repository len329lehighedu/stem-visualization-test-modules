"""Measure and fit tab: one noisy sample and a direct fit."""
import numpy as np
from bokeh.models import ColumnDataSource, Slider, Select, Button, Div
from bokeh.plotting import figure
from bokeh.layouts import column

from module_theme import control_panel, tab_layout, draw_points, draw_model, status_div, ok, error, facts_table, COLORS

TAB = {"id": "fit", "title": "Measure and fit", "order": 2}


def fit_tab_layout(engine, storage):
    """Build the measure-and-fit tab. Returns (layout, actions)."""
    design_sel = Select(title="Substrate concentrations", value="spread around Km",
                        options=list(engine.simulate.DESIGNS))
    noise_s = Slider(title="Noise SD (fraction)", start=0, end=0.3, value=0.08, step=0.01)
    model_sel = Select(title="Noise model", value="multiplicative",
                       options=["multiplicative", "additive"])
    n_s = Slider(title="Number of points", start=4, end=30, value=8, step=1)
    new_btn = Button(label="New random sample", button_type="primary")
    status = status_div()
    seed_box = {"seed": 0}
    meas_src = ColumnDataSource(dict(x=[], y=[]))
    fit_src = ColumnDataSource(dict(x=[], y=[]))
    true_src = ColumnDataSource(dict(x=[], y=[]))
    grid = engine.model.curve_grid()
    p = figure(title="Measured rates and direct fit", x_axis_label="[S] (mM)",
               y_axis_label="v (mM/min)", sizing_mode="stretch_width", height=420, x_axis_type="log")
    dots = draw_points(p, meas_src, "x", "y", "Measured rates")
    fit_line = draw_model(p, fit_src, "x", "y", "Direct fit")
    true_line = draw_model(p, true_src, "x", "y", "True curve")
    true_line.glyph.line_dash = "dashed"
    true_line.glyph.line_color = COLORS["truth"]
    est = facts_table({"Vmax estimate": "not fitted yet", "Km estimate": "not fitted yet"})

    def refresh():
        try:
            engine.check_inputs.validate(n_points=n_s.value, noise_sd=noise_s.value)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        run = engine.experiment.run_once(seed_box["seed"], design_sel.value, int(n_s.value),
                                         100.0, 10.0, noise_s.value, model_sel.value)
        storage["fit_run"] = run
        meas_src.data = dict(x=run["S"], y=run["v"])
        true_src.data = dict(x=grid, y=engine.model.michaelis_menten(grid, 100.0, 10.0))
        d = run["direct"]
        fit_src.data = dict(x=grid, y=engine.model.michaelis_menten(grid, d["vmax"], d["km"]))
        est.source.data = facts_table_data({"Vmax estimate": round(d["vmax"], 3),
                                            "Km estimate": round(d["km"], 3)})
        status.text = ok("Fitted one sample. Press the button for a new sample.")

    def new_sample():
        seed_box["seed"] += 1
        refresh()

    for w in (design_sel, noise_s, model_sel, n_s):
        w.on_change("value", lambda attr, old, new: refresh())
    new_btn.on_click(new_sample)
    refresh()
    panel = control_panel(("Measurement", [design_sel, noise_s, model_sel, n_s, new_btn]), ("Status", [status]))
    return tab_layout(panel, column(p, sizing_mode="stretch_width"), est, intro="Each fit is one estimate; samples differ."), {"new_sample": new_sample, "refresh": refresh}


def facts_table_data(values):
    """Return column data for a facts table from a dict of named values."""
    return dict(name=list(values.keys()), value=list(values.values()))
