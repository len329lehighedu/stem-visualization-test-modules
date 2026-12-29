"""Train forest tab: inputs, split and settings; scores of both splits side by side."""
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, Div, Button, MultiSelect, Select, Slider, Toggle
from bokeh.plotting import figure
from bokeh.transform import dodge

from module_theme import (control_panel, facts_table, ok, error, status_div,
                          tab_layout, COLORS)
from engine import check_datafile as cd

TAB = {"title": "Train forest", "order": 2}
DEFAULT_INPUTS = None
SPLIT_NAMES = ["train", "validation", "test"]
METHODS = ["random", "by_catalyst"]
METHOD_LABEL = {"random": "random split", "by_catalyst": "split by catalyst"}


def train_tab_layout(engine, storage):
    """Build the training tab. Returns (layout, actions)."""
    df, _ = engine.data()
    tmin, tmax = float(df["Temp"].min()), float(df["Temp"].max())
    numeric = cd.numeric_inputs(df)
    options = [(c, c + (" [outcome]" if c in cd.OUTCOME_COLUMNS else "")) for c in numeric]
    defaults = engine.default_inputs()
    inputs = MultiSelect(title="Input columns (outcome columns flagged)",
                         value=defaults, options=options, size=10)
    include = Toggle(label="Allow outcome inputs (leakage demo)",
                     active=False, button_type="warning")
    t_min = Slider(title="Training temperature, lower bound (deg C)",
                   start=tmin, end=tmax, value=tmin, step=1)
    t_max = Slider(title="Training temperature, upper bound (deg C)",
                   start=tmin, end=tmax, value=tmax, step=1)
    supports = ["all"] + sorted(str(s) for s in df["Support"].dropna().unique())
    support = Select(title="Training support", value="all", options=supports)
    frac = Slider(title="Validation and test fraction", start=0.1, end=0.3,
                  value=0.2, step=0.05)
    split_view = Select(title="Split that drives the other tabs",
                        value="by_catalyst",
                        options=[("by_catalyst", METHOD_LABEL["by_catalyst"]),
                                 ("random", METHOD_LABEL["random"])])
    trees = Slider(title="Number of trees", start=10, end=500, value=100, step=10)
    depth = Slider(title="Maximum depth", start=1, end=30, value=12, step=1)
    run_btn = Button(label="Train forest", button_type="primary")
    status = status_div()
    warn = Div(text="")
    explain = Div(text="", styles={"font-size": "14px", "color": "#2c3e50"})
    r2_src = ColumnDataSource({"split": SPLIT_NAMES, "random": [0.0, 0.0, 0.0],
                               "by_catalyst": [0.0, 0.0, 0.0]})
    r2_fig = figure(title="R2 by split: random against by catalyst", sizing_mode="stretch_width",
                    height=300, x_range=SPLIT_NAMES, y_axis_label="R2")
    r2_fig.vbar(x=dodge("split", -0.2, range=r2_fig.x_range), top="random", width=0.35,
                source=r2_src, color=COLORS["data"], legend_label="random split")
    r2_fig.vbar(x=dodge("split", 0.2, range=r2_fig.x_range), top="by_catalyst", width=0.35,
                source=r2_src, color=COLORS["truth"], legend_label="split by catalyst")
    table = facts_table({"split": "not trained yet"})
    # Refreshers of the other tabs; filled in by the caller through actions.
    listeners = []

    def current_inputs():
        return list(inputs.value)

    def check_inputs():
        try:
            cleaned = cd.validate_inputs(df, current_inputs(), include.active)
        except ValueError as err:
            warn.text = f"<p style='color:#b00020'>{err}</p>"
            return None
        text = cd.leakage_warning(cleaned)
        warn.text = (f"<p style='color:#b26a00'>{text}</p>" if text
                     else "<p>No leakage: inputs are conditions and composition.</p>")
        return cleaned

    def on_inputs_changed(attr, old, new):
        check_inputs()

    def on_include_changed(attr, old, new):
        check_inputs()
        run_btn.label = ("Train forest (leakage on)" if include.active
                         else "Train forest")

    def on_split_view_changed(attr, old, new):
        if "comparison" in storage:
            storage["run"] = storage["comparison"][split_view.value]
        for refresh_other in listeners:
            refresh_other()

    def refresh():
        run = storage.get("comparison")
        if run is None:
            status.text = ok("Data ready. Press Train forest.")
            return
        r2_src.data = {"split": SPLIT_NAMES,
                       **{m: [run[m]["scores"][n]["r2"] or 0.0 for n in SPLIT_NAMES]
                          for m in METHODS}}
        rows_item, rows_value = [], []
        for m in METHODS:
            for n in SPLIT_NAMES:
                rows_item.append(f"{METHOD_LABEL[m]}, {n} R2 / RMSE (% points)")
                rows_value.append(f"{round(run[m]['scores'][n]['r2'] or 0.0, 3)} / "
                                  f"{round(run[m]['scores'][n]['rmse'], 3)}")
        table.source.data = {"item": rows_item, "value": rows_value}
        explain.text = f"<p><b>Why the scores differ:</b> {run['explanation']}</p>"

    def train():
        try:
            sup = None if support.value == "all" else [support.value]
            run = engine.compare_splits(current_inputs(), include.active,
                                        (t_min.value, t_max.value), sup,
                                        frac.value, trees.value, depth.value)
        except ValueError as err:
            status.text = error(str(err))
            r2_src.data = {"split": SPLIT_NAMES, "random": [0.0, 0.0, 0.0],
                           "by_catalyst": [0.0, 0.0, 0.0]}
            return
        storage["comparison"] = run
        storage["run"] = run[split_view.value]
        refresh()
        for refresh_other in listeners:
            refresh_other()
        warn.text = (f"<p style='color:#b26a00'>{run['random']['warning']}</p>"
                     if run["random"]["warning"]
                     else "<p>No leakage: inputs are conditions and composition.</p>")
        status.text = ok(f"Trained both splits on {run['random']['scores']['train']['n']} rows "
                         f"(seed {run['random']['seed']}).")

    inputs.on_change("value", on_inputs_changed)
    include.on_change("active", on_include_changed)
    split_view.on_change("value", on_split_view_changed)
    run_btn.on_click(train)
    check_inputs()
    refresh()
    panel = control_panel(("Data", [inputs, include, t_min, t_max, support, frac]),
                          ("Model", [split_view, trees, depth]),
                          ("Run", [run_btn, status]))
    main = column(r2_fig, table, explain, warn, sizing_mode="stretch_width")
    layout = tab_layout(panel, main,
                        intro="Train a random forest on both splits and compare the scores side by side. A high training score alone does not show the model works on new data.")
    return layout, {"train": train, "refresh": refresh, "check_inputs": check_inputs,
                    "split_view": on_split_view_changed, "listeners": listeners}
