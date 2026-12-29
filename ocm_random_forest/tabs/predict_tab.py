"""Predict tab: C2 yield for a chosen catalyst and conditions, with tree-spread band."""
import numpy as np
from bokeh.layouts import column
from bokeh.models import (Button, ColumnDataSource, DataTable, Div, NumberFormatter,
                          Select, Slider, TableColumn)
from bokeh.plotting import figure

from engine import check_datafile as cd
from engine import predict as pr
from module_theme import (COLORS, control_panel, draw_model, draw_points, error, ok,
                          status_div, tab_layout)

TAB = {"title": "Predict", "order": 6}

TEMP_UNIT = "deg C"
# Flow units are not stored in the data file; these are the units the OCM experiments
# are reported in (sccm for gas flows). Keys not listed fall back to a plain label.
FLOW_UNITS = {"Total_flow": "sccm", "Ar_flow": "sccm", "CH4_flow": "sccm", "O2_flow": "sccm"}


def _flow_label(column):
    unit = FLOW_UNITS.get(column)
    return f"{column} ({unit})" if unit else column


def predict_tab_layout(engine, storage):
    """Build the Predict tab. Returns (layout, actions)."""
    df, _ = engine.data()
    cols = pr.input_columns(df)
    flows = cols["flows"]
    ratio_cols = ("CH4_flow", "O2_flow")
    ratio_on = all(c in flows for c in ratio_cols)
    slider_flows = list(flows)
    catalysts = sorted(df[cd.NAME].astype(str).unique())
    cat_select = Select(title="Catalyst", value=catalysts[0],
                        options=catalysts)
    temp = Slider(title=f"Temperature ({TEMP_UNIT})", start=0, end=1, value=0, step=1)
    flow_sliders = {c: Slider(title=_flow_label(c), start=0, end=1, value=0,
                              step=0.01) for c in slider_flows}
    if ratio_on and "CH4/O2" in flow_sliders:
        # Derived, read-only: shows CH4_flow / O2_flow so the controls never contradict.
        flow_sliders["CH4/O2"].update(title="CH4/O2 (derived, read-only)",
                                      disabled=True)
    ratio_text = Div(text="", styles={"font-size": "13px", "color": "#2c3e50"})
    run_btn = Button(label="Predict", button_type="primary")
    status = status_div()
    note = Div(text="", styles={"font-size": "13px", "color": "#4f5f6f"})

    result_src = ColumnDataSource({"x": [0.0], "y": [0.0], "lo": [0.0], "hi": [0.0]})
    result_fig = figure(title="Predicted C2 yield with tree-spread band",
                        sizing_mode="stretch_width", height=320,
                        x_axis_label="chosen point (single prediction; horizontal position has no meaning)",
                        y_axis_label="C2y (% yield)")
    result_fig.xaxis.major_tick_line_color = None
    result_fig.xaxis.minor_tick_line_color = None
    result_fig.xaxis.major_label_text_font_size = "0pt"
    result_fig.xaxis.ticker = []
    result_fig.segment(x0="x", y0="lo", x1="x", y1="hi", source=result_src,
                       line_width=10, line_color=COLORS["accent"], line_alpha=0.5,
                       legend_label="5th to 95th percentile of trees")
    result_fig.scatter(x="x", y="y", source=result_src, size=16, color=COLORS["prediction"],
                       legend_label="predicted C2 yield (mean of trees)")

    hist_src = ColumnDataSource({"left": [], "right": [], "top": []})
    hist_fig = figure(title="Individual tree predictions", sizing_mode="stretch_width",
                      height=280, x_axis_label="tree prediction of C2y (% yield)",
                      y_axis_label="number of trees")
    hist_fig.quad(left="left", right="right", bottom=0, top="top", source=hist_src,
                  fill_color=COLORS["data"], line_color="white")
    mean_src = ColumnDataSource({"x": [0.0, 0.0], "y": [0.0, 1.0]})
    hist_fig.line(x="x", y="y", source=mean_src, line_color=COLORS["prediction"],
                  line_width=3, legend_label="mean of trees (= displayed prediction)")

    train_src = ColumnDataSource({"temperature": [], "yield": []})
    point_src = ColumnDataSource({"temperature": [], "yield": []})
    train_fig = figure(title="Training data for this catalyst", sizing_mode="stretch_width",
                       height=320, x_axis_label=f"temperature ({TEMP_UNIT})",
                       y_axis_label="C2y (% yield)")
    draw_points(train_fig, train_src, "temperature", "yield", "train")
    train_fig.scatter(x="temperature", y="yield", source=point_src, marker="diamond",
                      size=16, color=COLORS["prediction"], legend_label="chosen point")

    nb_cols = [TableColumn(field="Temp", title=f"Temp ({TEMP_UNIT})"),
               TableColumn(field="Total_flow", title=_flow_label("Total_flow")),
               TableColumn(field=cd.TARGET, title="measured C2y",
                           formatter=NumberFormatter(format="0.000")),
               TableColumn(field="distance", title="distance",
                           formatter=NumberFormatter(format="0.000"))]
    nb_src = ColumnDataSource({c.field: [] for c in nb_cols})
    neighbours = DataTable(source=nb_src, columns=nb_cols, height=200,
                           sizing_mode="stretch_width")

    def current_values():
        vals = {cols["temperature"]: float(temp.value)}
        for c, s in flow_sliders.items():
            vals[c] = float(s.value)
        if ratio_on:
            vals["CH4/O2"] = _ratio(vals.get("CH4_flow"), vals.get("O2_flow"))
        return vals

    def _ratio(ch4, o2):
        if ch4 is None or o2 is None or o2 == 0:
            return float("nan")
        return float(ch4) / float(o2)

    def update_ratio_text():
        if not ratio_on:
            ratio_text.text = ""
            return
        r = _ratio(flow_sliders["CH4_flow"].value, flow_sliders["O2_flow"].value)
        shown = f"{r:.2f}" if np.isfinite(r) else "undefined (O2 flow is zero)"
        if np.isfinite(r) and "CH4/O2" in flow_sliders:
            s = flow_sliders["CH4/O2"]
            s.value = min(max(r, s.start), s.end)
        ratio_text.text = f"<b>CH4/O2 ratio</b> (from the flows above): {shown}"

    def set_defaults(catalyst):
        train = engine_train_rows()
        if train is None:
            return
        rng = pr.catalyst_range(train, catalyst, full_df=df,
                                inputs=[cols["temperature"]] + flows)
        if rng["no_rows"]:
            note.text = ("This catalyst has no training rows in the current split; "
                         "the range is taken from all of its experiments.")
        else:
            note.text = ""
        limits = pr.slider_limits(rng, [cols["temperature"]] + flows)
        t_lo, t_hi = limits[cols["temperature"]]
        temp.update(start=t_lo, end=t_hi, value=float(np.median(train.loc[
            train[cd.NAME].astype(str) == catalyst, cols["temperature"]])) if not rng["no_rows"] else (t_lo + t_hi) / 2)
        med = pr.median_fill(train, catalyst, flows) if not rng["no_rows"] else {
            c: float(df[df[cd.NAME].astype(str) == catalyst][c].median()) for c in flows}
        for c, s in flow_sliders.items():
            lo, hi = limits[c]
            s.update(start=lo, end=hi, value=min(max(med[c], lo), hi))
        update_ratio_text()
        train_rows = (df[df[cd.NAME].astype(str) == catalyst] if rng["no_rows"]
                      else train[train[cd.NAME].astype(str) == catalyst])
        train_src.data = {"temperature": train_rows[cols["temperature"]].to_numpy(float),
                          "yield": train_rows[cd.TARGET].to_numpy(float)}

    def engine_train_rows():
        bundle, _ = pr.forest_source(storage, engine)
        return bundle["frame"].iloc[bundle["split"]["train"]]

    def refresh():
        try:
            set_defaults(cat_select.value)
        except ValueError as err:
            status.text = error(str(err))
            return
        status.text = ok("Set the controls, then press Predict.")

    def predict():
        try:
            bundle, label = pr.forest_source(storage, engine)
            values = current_values()
            catalyst = cat_select.value
            values_full = dict(values)
            train = bundle["frame"].iloc[bundle["split"]["train"]]
            fill_cols = [c for c in bundle["inputs"] if c not in values_full]
            if fill_cols:
                values_full.update(pr.median_fill(train, catalyst, fill_cols, full_df=df))
            res = pr.predict_point(bundle, catalyst, values_full, full_df=df)
        except ValueError as err:
            status.text = error(str(err))
            return
        except Exception as err:  # keep the app alive; show the message
            status.text = error(f"Prediction failed: {err}")
            return
        trees = res["tree_predictions"]
        mean, lo, hi = res["mean"], res["p5"], res["p95"]
        result_src.data = {"x": [0.0], "y": [mean], "lo": [lo], "hi": [hi]}
        counts, edges = np.histogram(trees, bins=min(30, max(5, int(np.sqrt(len(trees))))))
        hist_src.data = {"left": edges[:-1], "right": edges[1:], "top": counts}
        mean_src.data = {"x": [mean, mean], "y": [0, max(int(counts.max()), 1)]}
        point_src.data = {"temperature": [float(values_full[cols["temperature"]])],
                          "yield": [mean]}
        scales = pr.scales_for(train, catalyst, [c for c in bundle["inputs"]])
        nb = pr.nearest_experiments(df, catalyst, values_full, scales)
        nb_src.data = {"Temp": nb[cols["temperature"]].to_numpy(float),
                       "Total_flow": nb["Total_flow"].to_numpy(float) if "Total_flow" in nb else [0.0] * len(nb),
                       cd.TARGET: nb[cd.TARGET].to_numpy(float),
                       "distance": nb["distance"].to_numpy(float)}
        msg = res["message"]
        text = f"Predicted {mean:.2f} % (band {lo:.2f} to {hi:.2f}) from {label}."
        status.text = error(msg) if msg else ok(text)

    cat_select.on_change("value", lambda attr, old, new: refresh())
    for c in ratio_cols:
        if c in flow_sliders:
            flow_sliders[c].on_change("value", lambda attr, old, new: update_ratio_text())
    run_btn.on_click(predict)
    refresh()
    panel = control_panel("Choose point", [cat_select, temp, *flow_sliders.values()],
                          ratio_text if ratio_on else None,
                          ("Run", [run_btn, status, note]))
    main = column(result_fig, hist_fig, train_fig, neighbours, sizing_mode="stretch_width")
    layout = tab_layout(panel, main,
                        intro="Choose a catalyst and conditions to get a predicted C2 yield. The band is the spread of the individual trees, not a guaranteed error. Outside the training range the forest has seen no experiments and may be wrong.")
    return layout, {"predict": predict, "refresh": refresh}
