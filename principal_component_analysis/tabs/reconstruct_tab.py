"""Reconstruct tab: rebuild one row from the kept components and the error curve."""
import numpy as np
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, Slider, Select, FactorRange, Div
from bokeh.plotting import figure
from bokeh.transform import dodge

from module_theme import control_panel, tab_layout, status_div, ok, error
from engine import pca
from engine.formatting import columns_used_text

TAB = {"order": 50, "title": "Reconstruct"}


def reconstruct_tab_layout(engine, storage):
    """Build the Reconstruct tab and return (layout, actions)."""
    kept = Slider(title="Components kept", start=1, end=2, value=2, step=1)
    row_pick = Select(title="Row to inspect", value="first row", options=["first row"])
    status = status_div()
    used = Div(text="")

    # Original and reconstructed values side by side, in original units.
    orig_src = ColumnDataSource(dict(var=[], orig=[], recon=[]))
    orig_fig = figure(title="Original and reconstructed row", x_range=FactorRange(), sizing_mode="stretch_width",
                      height=380, tools="hover,reset")
    # dodge() places the two bars side by side; VBar has no x_offset property in Bokeh 3.8.
    orig_fig.vbar(x=dodge("var", -0.2, range=orig_fig.x_range), top="orig", width=0.38, source=orig_src,
                  color="#4477aa", legend_label="original")
    orig_fig.vbar(x=dodge("var", 0.2, range=orig_fig.x_range), top="recon", width=0.38, source=orig_src,
                  color="#cc6677", legend_label="reconstructed")
    orig_fig.legend.location = "top_left"
    orig_fig.legend.orientation = "horizontal"
    orig_fig.yaxis.axis_label = "value (original units)"
    orig_fig.xaxis.axis_label = "variable"

    # Per-variable error as a ratio to its original value, so variables with small units stay readable.
    ratio_src = ColumnDataSource(dict(var=[], ratio=[]))
    ratio_fig = figure(title="Error for each variable as a ratio to its original value",
                       x_range=FactorRange(), sizing_mode="stretch_width", height=320, tools="hover,reset")
    ratio_fig.vbar(x="var", top="ratio", width=0.6, source=ratio_src, color="#117733")
    ratio_fig.yaxis.axis_label = "|reconstructed - original| / |original|"
    ratio_fig.xaxis.axis_label = "variable"

    err_src = ColumnDataSource(dict(k=[], mse=[]))
    err_fig = figure(title="Mean squared reconstruction error against components kept", sizing_mode="stretch_width",
                     height=380, y_axis_type="log", tools="hover,reset")
    err_fig.line(x="k", y="mse", source=err_src, line_width=2, color="#4477aa")
    err_fig.scatter(x="k", y="mse", source=err_src, size=8, color="#4477aa")
    err_fig.xaxis.axis_label = "components kept"
    err_fig.yaxis.axis_label = "mean squared error (per entry)"

    def refresh():
        run = storage.get("fit")
        if run is None:
            status.text = error("Run an analysis on the Data tab first.")
            return
        p = run["p"]
        kept.end = max(1, p)
        kept.value = min(max(1, kept.value), p)
        names = ["first row"] + [f"row {i}" for i in range(1, run["X"].shape[0])]
        row_pick.options = names
        if row_pick.value not in names:
            row_pick.value = "first row"
        idx = names.index(row_pick.value)
        k = int(kept.value)
        recon, _ = pca.reconstruct(run, k)
        cols = run["columns"]
        orig_vals = np.asarray(run["X"][idx], dtype=float)
        recon_vals = np.asarray(recon[idx], dtype=float)
        orig_fig.x_range.factors = cols
        orig_src.data = dict(var=cols, orig=[float(v) for v in orig_vals],
                             recon=[float(v) for v in recon_vals])
        denom = np.where(np.abs(orig_vals) > 0, np.abs(orig_vals), np.nan)
        ratios = np.nan_to_num(np.abs(recon_vals - orig_vals) / denom, nan=0.0)
        ratio_fig.x_range.factors = cols
        ratio_src.data = dict(var=cols, ratio=[float(v) for v in ratios])
        ks = list(range(1, p + 1))
        mses = [pca.reconstruction_error(run, run["X"], j) for j in ks]
        pos = [(j, m) for j, m in zip(ks, mses) if m > 0]
        err_src.data = dict(k=[j for j, _ in pos], mse=[m for _, m in pos])
        used.text = columns_used_text(cols)
        status.text = ok(f"Rebuilt from {k} component(s). Error is the mean squared error per entry.")

    kept.on_change("value", lambda attr, old, new: refresh())
    row_pick.on_change("value", lambda attr, old, new: refresh())
    refresh()

    panel = control_panel(("Reconstruction", [kept, row_pick]), ("Status", [status]))
    main = column(used, orig_fig, ratio_fig, err_fig, sizing_mode="stretch_width")
    layout = tab_layout(panel, main, intro="Drop components and see what is lost. Each row is rebuilt from the kept components and compared with the original; the middle chart shows the error for each variable as a share of its own original value.")
    return layout, {"refresh": refresh}
