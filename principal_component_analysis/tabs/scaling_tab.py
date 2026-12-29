"""Scaling tab: the standardize toggle refits the shared run; a paired comparison shows both fits."""
import numpy as np
from bokeh.layouts import column
from bokeh.models import Button, ColumnDataSource, Div, FactorRange, Select
from bokeh.plotting import figure
from bokeh.transform import dodge

from engine.formatting import columns_used_text
from module_theme import control_panel, error, ok, status_div, tab_layout

TAB = {"order": 40, "title": "Scaling"}


def _grouped(fig, src, cat, first, second, first_name, second_name):
    """Two bars per category, offset side by side, so neither hides the other."""
    # dodge() shifts each bar by a fraction of a category; VBar has no x_offset property in Bokeh 3.8.
    fig.vbar(x=dodge(cat, -0.2, range=fig.x_range), top=first, width=0.38, source=src, color="#4477aa",
             legend_label=first_name)
    fig.vbar(x=dodge(cat, 0.2, range=fig.x_range), top=second, width=0.38, source=src, color="#cc6677",
             legend_label=second_name)
    fig.legend.location = "top_left"
    fig.legend.orientation = "horizontal"


def scaling_tab_layout(engine, storage):
    """Build the Scaling tab and return (layout, actions)."""
    storage.setdefault("standardize", True)
    standardize = Select(title="Standardize variables (applies to all tabs)",
                         value="yes" if storage["standardize"] else "no", options=["yes", "no"])
    compare_btn = Button(label="Compare standardized and unstandardized", button_type="primary")
    status = status_div()
    used = Div(text="")

    load_src = ColumnDataSource(dict(var=[], std=[], raw=[]))
    load_fig = figure(title="PC1 loadings, standardized versus unstandardized", sizing_mode="stretch_width",
                      height=380, x_range=FactorRange(), tools="hover,reset")
    _grouped(load_fig, load_src, "var", "std", "raw", "standardized", "unstandardized")
    load_fig.yaxis.axis_label = "PC1 loading (absolute value)"
    load_fig.xaxis.axis_label = "variable"

    ratio_src = ColumnDataSource(dict(comp=[], std=[], raw=[]))
    ratio_fig = figure(title="Variance ratio per component, standardized versus unstandardized",
                       sizing_mode="stretch_width", height=380, x_range=FactorRange(), tools="hover,reset")
    _grouped(ratio_fig, ratio_src, "comp", "std", "raw", "standardized", "unstandardized")
    ratio_fig.yaxis.axis_label = "variance ratio"
    ratio_fig.xaxis.axis_label = "component"

    def refresh():
        run = storage.get("fit")
        if run is None:
            status.text = error("Run an analysis on the Data tab first.")
            return
        used.text = columns_used_text(run["columns"])
        comp = storage.get("compare")
        if comp is None:
            # Draw the newest run (standardize as chosen) so the tab is never empty on open.
            cols = run["columns"]
            load_fig.x_range.factors = cols
            load_src.data = dict(var=cols,
                                 std=[float(abs(v)) for v in run["loadings"][0]],
                                 raw=[float(abs(v)) for v in run["loadings"][0]])
            labels = [str(i) for i in range(1, run["p"] + 1)]
            ratio_fig.x_range.factors = labels
            ratio_src.data = dict(comp=labels,
                                  std=[float(v) for v in run["ratios"]],
                                  raw=[float(v) for v in run["ratios"]])
            status.text = ok("Showing the current run. Press Compare to fit both versions.")
            return
        std_run, raw_run = comp
        cols = std_run["columns"]
        load_fig.x_range.factors = cols
        load_src.data = dict(var=cols,
                             std=[float(abs(v)) for v in std_run["loadings"][0]],
                             raw=[float(abs(v)) for v in raw_run["loadings"][0]])
        labels = [str(i) for i in range(1, std_run["p"] + 1)]
        ratio_fig.x_range.factors = labels
        ratio_src.data = dict(comp=labels,
                              std=[float(v) for v in std_run["ratios"]],
                              raw=[float(v) for v in raw_run["ratios"]])
        status.text = ok("Both fits shown.")

    def compare():
        df = storage.get("frame")
        if df is None or storage.get("columns") is None:
            status.text = error("Run an analysis on the Data tab first.")
            return
        try:
            storage["compare"] = engine.compare(df, storage["columns"])
        except ValueError as exc:
            status.text = error(str(exc))
            return
        refresh()

    def on_standardize(attr, old, new):
        """Store the shared choice and refit the same columns, so every tab shows the new components."""
        storage["standardize"] = (new == "yes")
        df = storage.get("frame")
        if df is None or storage.get("columns") is None:
            status.text = ok("Setting saved; it applies when you run PCA on the Data tab.")
            return
        try:
            storage["fit"] = engine.fit(df, storage["columns"], standardize=storage["standardize"])
        except ValueError as exc:
            status.text = error(str(exc))
            return
        storage.pop("compare", None)
        status.text = ok("Refitted with standardize = " + new + ". Loadings, Variance, Biplot and Reconstruct now use it.")
        refresh()

    standardize.on_change("value", on_standardize)
    compare_btn.on_click(compare)
    refresh()

    panel = control_panel(("Scaling", [standardize]), ("Compare", [compare_btn, status]))
    main = column(used, load_fig, ratio_fig, sizing_mode="stretch_width")
    layout = tab_layout(panel, main, intro="Toggle standardization on and off. The setting applies to every tab at once, so Loadings, Variance, Biplot and Reconstruct update as you switch. Watch which variable dominates PC1 when units differ.")
    return layout, {"run_compare": compare, "refresh": refresh}
