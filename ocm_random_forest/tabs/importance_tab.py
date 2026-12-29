"""Importance and what-if tab: impurity importances and one-prediction sliders."""
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, Button, Slider, TableColumn, DataTable, Div
from bokeh.plotting import figure

from module_theme import (control_panel, facts_table, draw_model, ok, error,
                          status_div, tab_layout, COLORS)

TAB = {"title": "Importance and what-if", "order": 5}

NEAREST_FIELDS = ["Name", "Temp", "CH4/O2", "C2y", "predicted", "distance"]
LINK_TEXT = ("For the next experiment to run, see the Next experiment tab: it proposes "
             "five unmeasured conditions and shows how exploit and explore differ.")


def importance_tab_layout(engine, storage):
    """Build importance bars and the what-if panel. Returns (layout, actions).

    Two independent what-if curves: one over temperature (driven by the
    temperature slider) and one over CH4/O2 (driven by the ratio slider). Each
    is shown only when its variable is an input of the forest.
    """
    temp = Slider(title="What-if temperature (deg C)", start=500, end=1000,
                  value=800, step=1)
    ratio = Slider(title="What-if CH4/O2 ratio", start=0.5, end=10, value=4, step=0.1)
    run_btn = Button(label="Update importance and prediction", button_type="primary")
    status = status_div()
    imp_src = ColumnDataSource({"input": [], "importance": []})
    imp_fig = figure(title="Impurity importance (sums to 1)", sizing_mode="stretch_width", height=380,
                     y_range=[], x_axis_label="importance")
    imp_fig.hbar(y="input", right="importance", height=0.6, source=imp_src,
                 color=COLORS["data"])
    value_table = facts_table({"predicted C2y (% yield) at temperature": "not computed",
                               "predicted C2y (% yield) at CH4/O2": "not computed"})

    temp_src = {"curve": ColumnDataSource({"x": [], "y": []}),
                "near": ColumnDataSource({"x": [], "y": []}),
                "mark": ColumnDataSource({"x": [], "y": []})}
    ratio_src = {"curve": ColumnDataSource({"x": [], "y": []}),
                 "near": ColumnDataSource({"x": [], "y": []}),
                 "mark": ColumnDataSource({"x": [], "y": []})}

    def make_fig(title, xlabel, src):
        fig = figure(title=title, sizing_mode="stretch_width", height=380,
                     x_axis_label=xlabel, y_axis_label="predicted C2y (% yield)")
        draw_model(fig, src["curve"], "x", "y", "predicted curve")
        fig.scatter(x="x", y="y", source=src["near"], color=COLORS["data"],
                    legend_label="nearest real experiments")
        fig.scatter(x="x", y="y", source=src["mark"], color=COLORS["truth"],
                    marker="diamond", size=14, legend_label="current setting")
        return fig

    temp_fig = make_fig("Predicted C2y against temperature", "temperature (deg C)", temp_src)
    ratio_fig = make_fig("Predicted C2y against CH4/O2", "CH4/O2 ratio", ratio_src)

    nearest_cols = [TableColumn(field="Name", title="Catalyst", width=260),
                    TableColumn(field="Temp", title="Temp (deg C)"),
                    TableColumn(field="CH4/O2", title="CH4/O2"),
                    TableColumn(field="C2y", title="measured C2y"),
                    TableColumn(field="predicted", title="predicted C2y"),
                    TableColumn(field="distance", title="distance")]
    near_table_src = ColumnDataSource({c: [] for c in NEAREST_FIELDS})
    near_table = DataTable(source=near_table_src, columns=nearest_cols, width=760,
                           height=200)

    def set_curve(src, res, setting, column):
        near = res["nearest"]
        src["curve"].data = {"x": res["grid"], "y": res["curve"]}
        src["near"].data = {"x": near[column].to_numpy(float),
                            "y": near["C2y"].to_numpy(float)}
        src["mark"].data = {"x": [setting], "y": [res["value"]]}

    def set_nearest(res):
        near = res["nearest"]
        near_table_src.data = {
            "Name": [str(v) for v in near["Name"]],
            "Temp": near["Temp"].to_numpy(float).round(1),
            "CH4/O2": near["CH4/O2"].to_numpy(float).round(2),
            "C2y": near["C2y"].to_numpy(float).round(2),
            "predicted": near["predicted"].to_numpy(float).round(2),
            "distance": near["distance"].to_numpy(float).round(3),
        }

    def update():
        run = storage.get("run")
        if run is None:
            status.text = error("Train a forest first.")
            return
        names = run["inputs"]
        pairs = sorted(zip(names, run["fit"]["importances"]), key=lambda t: t[1])
        imp_src.data = {"input": [p[0] for p in pairs],
                        "importance": [float(p[1]) for p in pairs]}
        imp_fig.y_range.factors = [p[0] for p in pairs]
        parts, texts = [], {}
        nearest_shown = None
        if "Temp" in names:
            res = engine.whatif(run, "Temp", temp.value)
            set_curve(temp_src, res, temp.value, "Temp")
            texts["predicted C2y (% yield) at temperature"] = round(res["value"], 3)
            parts.append(f"{res['value']:.2f} % at {temp.value:g} deg C")
            nearest_shown = res
        else:
            texts["predicted C2y (% yield) at temperature"] = "temperature not an input"
        if "CH4/O2" in names:
            res = engine.whatif(run, "CH4/O2", ratio.value)
            set_curve(ratio_src, res, ratio.value, "CH4/O2")
            texts["predicted C2y (% yield) at CH4/O2"] = round(res["value"], 3)
            parts.append(f"{res['value']:.2f} % at CH4/O2 {ratio.value:g}")
            if nearest_shown is None:
                nearest_shown = res
        else:
            texts["predicted C2y (% yield) at CH4/O2"] = "CH4/O2 not an input"
        if nearest_shown is not None:
            set_nearest(nearest_shown)
        value_table.source.data = {"item": list(texts), "value": list(texts.values())}
        status.text = ok("Predicted C2y " + "; ".join(parts) + ".") if parts else error(
            "Neither temperature nor CH4/O2 is an input of this forest.")

    run_btn.on_click(update)
    temp.on_change("value", lambda attr, old, new: update() if storage.get("run") else None)
    ratio.on_change("value", lambda attr, old, new: update() if storage.get("run") else None)
    update()
    panel = control_panel(("What-if", [temp, ratio]), ("Run", [run_btn, status]))
    main = column(imp_fig, value_table, temp_fig, ratio_fig, near_table, Div(text=LINK_TEXT),
                  sizing_mode="stretch_width")
    layout = tab_layout(panel, main,
                        intro="See which conditions the forest relies on, then change temperature or CH4/O2 for one prediction.")
    return layout, {"update": update, "refresh": update}
