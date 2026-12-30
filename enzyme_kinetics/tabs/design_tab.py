"""Design tab: where substrate concentrations are measured and the spread they give."""
import numpy as np
from bokeh.models import ColumnDataSource, Slider, Select, Button
from bokeh.plotting import figure
from bokeh.layouts import column

from module_theme import control_panel, tab_layout, draw_points, status_div, ok, error, facts_table, COLORS
from tabs.fit_tab import facts_table_data

TAB = {"id": "design", "title": "Design", "order": 6}


def design_tab_layout(engine, storage):
    """Build the substrate-design tab. Returns (layout, actions)."""
    design_sel = Select(title="Substrate design", value="spread around Km",
                        options=list(engine.simulate.DESIGNS))
    n_s = Slider(title="Number of points", start=4, end=30, value=8, step=1)
    run_btn = Button(label="Run 200 repeats", button_type="primary")
    status = status_div()
    grid = engine.model.curve_grid()
    pts_src = ColumnDataSource(dict(x=[], y=[]))
    true_src = ColumnDataSource(dict(x=grid, y=engine.model.michaelis_menten(grid, 100.0, 10.0)))
    est_src = ColumnDataSource(dict(x=[], y=[]))
    p = figure(title="Where measurements are taken", x_axis_label="[S] (mM)",
               y_axis_label="v (mM/min)", sizing_mode="stretch_width", height=380, x_axis_type="log")
    draw_points(p, pts_src, "x", "y", "Design points")
    p.line(x="x", y="y", source=true_src, line_dash="dashed", line_color=COLORS["truth"],
           legend_label="True curve")
    q = figure(title="Spread of estimates", x_axis_label="Km estimate (mM)",
               y_axis_label="Vmax estimate (mM/min)", sizing_mode="stretch_width", height=380)
    draw_points(q, est_src, "x", "y", "Direct-fit estimates")
    summary = facts_table({"Km RMSE (direct)": "not run"})

    def refresh():
        try:
            engine.check_inputs.validate(n_points=n_s.value)
            S = engine.simulate.substrate_grid(design_sel.value, 10.0, int(n_s.value))
        except ValueError as exc:
            status.text = error(str(exc))
            return
        pts_src.data = dict(x=S, y=engine.model.michaelis_menten(S, 100.0, 10.0))
        status.text = ok("Design shown. Press the button to run 200 repeats.")

    def run_200():
        refresh()
        res = engine.experiment.run_repeats(seed=12345, n_repeats=200, design=design_sel.value,
                                            n_points=int(n_s.value), noise_sd=0.08,
                                            noise_model="multiplicative")
        est_src.data = dict(x=res["direct_km"], y=res["direct_vmax"])
        s = res["summary"]["direct"]
        summary.source.data = facts_table_data({
            "Km RMSE (direct)": round(s["km"]["rmse"], 3),
            "Vmax RMSE (direct)": round(s["vmax"]["rmse"], 3)})
        status.text = ok("200 repeats done for this design.")

    design_sel.on_change("value", lambda attr, old, new: refresh())
    n_s.on_change("value", lambda attr, old, new: refresh())
    run_btn.on_click(run_200)
    refresh()
    panel = control_panel(("Design", [design_sel, n_s]), ("Run", [run_btn, status]))
    return tab_layout(panel, column(p, q, sizing_mode="stretch_width"), summary, intro="Points around Km pin down both parameters."), {"run_200": run_200, "refresh": refresh}
