"""Explore data tab: row counts, catalysts, column list, C2y spread and temperature scatter."""
import numpy as np
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, Div, Button, Select, Slider
from bokeh.plotting import figure

from module_theme import (control_panel, draw_points, facts_table, ok, error,
                          status_div, tab_layout, COLORS)
from engine import check_datafile as cd
from engine.metrics import plot_sample

TAB = {"title": "Explore data", "order": 1}


def explore_tab_layout(engine, storage):
    """Build the explorer. Returns (layout, actions)."""
    df, dropped = engine.data()
    tmin, tmax = float(df["Temp"].min()), float(df["Temp"].max())
    temp_min = Slider(title="Temperature window, lower bound (deg C), view only",
                      start=tmin, end=tmax, value=tmin, step=1)
    temp_max = Slider(title="Temperature window, upper bound (deg C), view only",
                      start=tmin, end=tmax, value=tmax, step=1)
    supports = ["all"] + sorted(str(s) for s in df["Support"].dropna().unique())
    support = Select(title="Support, view only", value="all", options=supports)
    show_btn = Button(label="Show summary table", button_type="primary")
    status = status_div()
    scatter_src = ColumnDataSource({"x": [], "y": []})
    hist_src = ColumnDataSource({"left": [], "right": [], "top": []})

    counts = facts_table({"rows read": 0, "rows dropped (C2y missing)": 0,
                          "rows shown in this view": 0,
                          "catalysts in this view": 0})
    catalyst_table = facts_table({"catalyst": "not computed"}, name="Catalyst",
                                 value="Rows in this view")
    hist_fig = figure(title="C2 yield distribution", sizing_mode="stretch_width", height=340,
                      x_axis_label="C2y (% yield)", y_axis_label="count of experiments")
    hist_fig.quad(left="left", right="right", bottom=0, top="top",
                  source=hist_src, fill_color=COLORS["data"], line_color="white")
    temp_fig = figure(title="Temperature against C2 yield", sizing_mode="stretch_width", height=340,
                      x_axis_label="Temp (deg C)", y_axis_label="C2y (% yield)")
    draw_points(temp_fig, scatter_src, "x", "y", "experiments")
    desc_div = Div(text="")

    def view_frame():
        lo, hi = sorted([temp_min.value, temp_max.value])
        sup = None if support.value == "all" else [support.value]
        view = df[(df["Temp"] >= lo) & (df["Temp"] <= hi)]
        if sup:
            view = view[view["Support"].isin(sup)]
        return view.reset_index(drop=True)

    def refresh():
        view = view_frame()
        n_cat = int(view[cd.NAME].nunique())
        counts.source.data = {"item": ["rows read", "rows dropped (C2y missing)",
                                       "rows shown in this view", "catalysts in this view"],
                              "value": [f"{len(df) + dropped:,}", f"{dropped:,}",
                                        f"{len(view):,}", f"{n_cat:,}"]}
        if len(view) < 1:
            status.text = error("No experiments in this view; widen the window.")
            hist_src.data = {"left": [], "right": [], "top": []}
            scatter_src.data = {"x": [], "y": []}
            catalyst_table.source.data = {"catalyst": [], "value": []}
            return
        cat_counts = view[cd.NAME].astype(str).value_counts()
        catalyst_table.source.data = {"catalyst": [str(c) for c in cat_counts.index],
                                      "value": [int(v) for v in cat_counts.values]}
        y = view[cd.TARGET].to_numpy(float)
        counts_h, edges = np.histogram(y, bins=30)
        hist_src.data = {"left": edges[:-1], "right": edges[1:], "top": counts_h}
        idx = plot_sample(len(view), 0)
        scatter_src.data = {"x": view["Temp"].to_numpy(float)[idx],
                            "y": y[idx]}
        temp_fig.title.text = (f"Temperature against C2 yield "
                               f"(showing {len(idx)} of {len(view)} rows)")
        status.text = ok(f"Showing {len(view)} experiments from {n_cat} catalysts.")

    def show_table():
        summ = engine.summary()
        desc_div.text = summ["describe"].round(3).to_html()
        cols = ", ".join(summ["columns"])
        desc_div.text = (f"<p><b>Columns:</b> {cols}</p>" + desc_div.text)
        status.text = ok("Summary table updated.")

    temp_min.on_change("value", lambda attr, old, new: refresh())
    temp_max.on_change("value", lambda attr, old, new: refresh())
    support.on_change("value", lambda attr, old, new: refresh())
    show_btn.on_click(show_table)
    refresh()
    panel = control_panel(("Data", [temp_min, temp_max, support, show_btn, status]))
    main = column(counts, catalyst_table, hist_fig, temp_fig, desc_div,
                  sizing_mode="stretch_width")
    layout = tab_layout(panel, main,
                        intro="Look at the experiments before any modelling. These filters change only this view.")
    return layout, {"refresh": refresh, "show_table": show_table}
