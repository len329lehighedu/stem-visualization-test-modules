"""200 repeats tab: spread of estimates from both methods."""
import numpy as np
from bokeh.models import ColumnDataSource, Slider, Select, Button, DataTable, TableColumn, Div
from bokeh.plotting import figure
from bokeh.layouts import column
from bokeh.transform import dodge

from module_theme import control_panel, tab_layout, draw_points, status_div, ok, error, facts_table, COLORS
from tabs.fit_tab import facts_table_data

TAB = {"id": "spread", "title": "200 repeats", "order": 4}


def spread_tab_layout(engine, storage):
    """Build the 200-repeat tab. Returns (layout, actions)."""
    noise_s = Slider(title="Noise SD (fraction)", start=0, end=0.3, value=0.08, step=0.01)
    model_sel = Select(title="Noise model", value="multiplicative",
                       options=["multiplicative", "additive"])
    n_s = Slider(title="Number of points", start=4, end=30, value=8, step=1)
    run_btn = Button(label="Run 200 repeats", button_type="primary")
    status = status_div()
    direct_src = ColumnDataSource(dict(x=[], y=[]))
    lb_src = ColumnDataSource(dict(x=[], y=[]))
    true_src = ColumnDataSource(dict(x=[10.0], y=[100.0]))
    bar_src = ColumnDataSource(dict(x=[], top=[]))
    lb_bar_src = ColumnDataSource(dict(x=[], top=[]))
    p = figure(title="Estimates across 200 repeats", x_axis_label="Km estimate (mM)",
               y_axis_label="Vmax estimate (mM/min)", sizing_mode="stretch_width", height=420)
    draw_points(p, direct_src, "x", "y", "Direct fit", color=COLORS["train"])
    draw_points(p, lb_src, "x", "y", "Lineweaver-Burk", color=COLORS["validation"])
    p.scatter(x="x", y="y", source=true_src, marker="diamond", size=14, color=COLORS["truth"],
              legend_label="True value")
    bars = figure(title="Bias and RMSE (relative to truth)",
                  x_range=["Km bias", "Km RMSE", "Vmax bias", "Vmax RMSE"],
                  y_axis_label="Error relative to truth (fraction)",
                  sizing_mode="stretch_width", height=300)
    # Grouped bars: dodge shifts the direct-fit bar left and the Lineweaver-Burk bar right within each category.
    bars.vbar(x=dodge("x", -0.2, range=bars.x_range), top="top", source=bar_src, width=0.35,
              color=COLORS["train"], legend_label="Direct fit")
    bars.vbar(x=dodge("x", 0.2, range=bars.x_range), top="top", source=lb_bar_src, width=0.35,
              color=COLORS["validation"], legend_label="Lineweaver-Burk")
    bars.legend.location = "top_left"
    summary = facts_table({"Lineweaver-Burk invalid fits": 0})
    table_src = ColumnDataSource(dict(measure=[], direct=[], lb=[]))
    table = DataTable(
        source=table_src, index_position=None, height=160, sizing_mode="stretch_width",
        columns=[TableColumn(field="measure", title="Measure (relative)"),
                 TableColumn(field="direct", title="Direct fit"),
                 TableColumn(field="lb", title="Lineweaver-Burk")])

    def refresh():
        pass

    def run_200():
        try:
            engine.check_inputs.validate(n_points=n_s.value, noise_sd=noise_s.value)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        res = engine.experiment.run_repeats(seed=12345, n_repeats=200,
                                            n_points=int(n_s.value), noise_sd=noise_s.value,
                                            noise_model=model_sel.value)
        storage["spread"] = res
        direct_src.data = dict(x=res["direct_km"], y=res["direct_vmax"])
        lb_src.data = dict(x=res["lb_km"], y=res["lb_vmax"])
        s = res["summary"]
        labels = ["Km bias", "Km RMSE", "Vmax bias", "Vmax RMSE"]
        d_vals = [s["direct"]["km"]["bias"] / 10.0, s["direct"]["km"]["rmse"] / 10.0,
                  s["direct"]["vmax"]["bias"] / 100.0, s["direct"]["vmax"]["rmse"] / 100.0]
        l_vals = [s["lb"]["km"]["bias"] / 10.0, s["lb"]["km"]["rmse"] / 10.0,
                  s["lb"]["vmax"]["bias"] / 100.0, s["lb"]["vmax"]["rmse"] / 100.0]
        bar_src.data = dict(x=labels, top=d_vals)
        lb_bar_src.data = dict(x=labels, top=l_vals)
        table_src.data = dict(
            measure=["Km bias", "Km RMSE", "Vmax bias", "Vmax RMSE"],
            direct=[round(v, 4) for v in d_vals],
            lb=[round(v, 4) for v in l_vals])
        summary.source.data = facts_table_data({"Lineweaver-Burk invalid fits": res["lb_invalid"]})
        status.text = ok("200 repeats done. Read the centre (bias) and width (spread).")

    run_btn.on_click(run_200)
    panel = control_panel(("Measurement", [noise_s, model_sel, n_s]), ("Run", [run_btn, status]))
    main = column(p, bars, Div(text="<b>Bias and RMSE, relative to truth</b>"), table,
                  sizing_mode="stretch_width")
    return tab_layout(panel, main, summary, intro="Each dot is one repeated experiment."), {"run_200": run_200, "refresh": refresh}
