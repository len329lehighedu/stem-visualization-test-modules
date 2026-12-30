"""Two methods tab: Lineweaver-Burk line and direct curve fit on the same sample."""
from bokeh.models import ColumnDataSource, Slider, Button, Select
from bokeh.plotting import figure
from bokeh.layouts import column

from module_theme import control_panel, tab_layout, draw_points, draw_model, status_div, ok, error, facts_table, COLORS
from tabs.fit_tab import facts_table_data

TAB = {"id": "methods", "title": "Two methods", "order": 3}


def methods_tab_layout(engine, storage):
    """Build the two methods tab. Returns (layout, actions)."""
    new_btn = Button(label="New random sample", button_type="primary")
    design_sel = Select(title="Substrate concentrations", value="spread around Km",
                        options=list(engine.simulate.DESIGNS))
    noise_s = Slider(title="Noise SD (fraction)", start=0, end=0.3, value=0.08, step=0.01)
    n_s = Slider(title="Number of points", start=4, end=30, value=8, step=1)
    status = status_div()
    seed_box = {"seed": 0}
    grid = engine.model.curve_grid()
    meas_src = ColumnDataSource(dict(x=[], y=[]))
    direct_src = ColumnDataSource(dict(x=[], y=[]))
    true_src = ColumnDataSource(dict(x=[], y=[]))
    rec_src = ColumnDataSource(dict(x=[], y=[]))
    lb_src = ColumnDataSource(dict(x=[], y=[]))
    true_rec_src = ColumnDataSource(dict(x=[], y=[]))
    pd = figure(title="Direct nonlinear fit", x_axis_label="[S] (mM)",
                y_axis_label="v (mM/min)", sizing_mode="stretch_width", height=380, x_axis_type="log")
    draw_points(pd, meas_src, "x", "y", "Measured rates")
    draw_model(pd, direct_src, "x", "y", "Direct fit")
    tl = draw_model(pd, true_src, "x", "y", "True curve")
    tl.glyph.line_dash = "dashed"
    tl.glyph.line_color = COLORS["truth"]
    pl = figure(title="Lineweaver-Burk line", x_axis_label="1/[S] (1/mM)",
                y_axis_label="1/v (1/(mM/min))", sizing_mode="stretch_width", height=380)
    draw_points(pl, rec_src, "x", "y", "Reciprocal points")
    draw_model(pl, lb_src, "x", "y", "Lineweaver-Burk line")
    tr = draw_model(pl, true_rec_src, "x", "y", "True reciprocal line")
    tr.glyph.line_dash = "dashed"
    tr.glyph.line_color = COLORS["truth"]
    est = facts_table({"Direct Vmax": "n/a", "Direct Km": "n/a",
                       "Lineweaver-Burk Vmax": "n/a", "Lineweaver-Burk Km": "n/a"})

    def refresh():
        try:
            engine.check_inputs.validate(n_points=n_s.value, noise_sd=noise_s.value)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        run = engine.experiment.run_once(seed_box["seed"], design_sel.value, int(n_s.value),
                                         100.0, 10.0, noise_s.value, "multiplicative")
        S, v = run["S"], run["v"]
        meas_src.data = dict(x=S, y=v)
        true_src.data = dict(x=grid, y=engine.model.michaelis_menten(grid, 100.0, 10.0))
        d = run["direct"]
        direct_src.data = dict(x=grid, y=engine.model.michaelis_menten(grid, d["vmax"], d["km"]))
        pts = engine.fitting.reciprocal_points(S, v)
        rec_src.data = dict(x=pts["x"], y=pts["y"])
        xs = 1.0 / grid
        true_rec_src.data = dict(x=xs, y=engine.model.reciprocal_line(100.0, 10.0)[0]
                                 + engine.model.reciprocal_line(100.0, 10.0)[1] * xs)
        lb = run["lb"]
        if lb["status"] == "valid":
            lb_src.data = dict(x=xs, y=lb["intercept"] + lb["slope"] * xs)
            lb_txt = (round(lb["vmax"], 3), round(lb["km"], 3))
        else:
            lb_src.data = dict(x=[], y=[])
            lb_txt = ("invalid", "invalid")
        est.source.data = facts_table_data({"Direct Vmax": round(d["vmax"], 3),
                                            "Direct Km": round(d["km"], 3),
                                            "Lineweaver-Burk Vmax": lb_txt[0],
                                            "Lineweaver-Burk Km": lb_txt[1]})
        status.text = ok("Both methods fitted the same sample.")

    def new_sample():
        seed_box["seed"] += 1
        refresh()

    design_sel.on_change("value", lambda attr, old, new: refresh())
    noise_s.on_change("value", lambda attr, old, new: refresh())
    n_s.on_change("value", lambda attr, old, new: refresh())
    new_btn.on_click(new_sample)
    refresh()
    panel = control_panel(("Run", [new_btn]), ("Measurement", [design_sel, noise_s, n_s]), ("Status", [status]))
    return tab_layout(panel, column(pd, pl, sizing_mode="stretch_width"), est, intro="Same data, two methods."), {"new_sample": new_sample, "refresh": refresh}
