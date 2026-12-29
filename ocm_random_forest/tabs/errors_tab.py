"""Error breakdown tab: test MAE and bias per catalyst or temperature band."""
import numpy as np
from bokeh.models import ColumnDataSource, Button, Select
from bokeh.plotting import figure

from module_theme import (control_panel, ok, error, status_div, tab_layout,
                          COLORS)

TAB = {"title": "Error breakdown", "order": 4}


def errors_tab_layout(engine, storage):
    """Build the error breakdown. Returns (layout, actions)."""
    group = Select(title="Group by", value="catalyst",
                   options=[("catalyst", "catalyst"), ("temperature", "50 K temperature band")])
    run_btn = Button(label="Compute breakdown", button_type="primary")
    status = status_div()
    mae_src = ColumnDataSource({"group": [], "mae": []})
    bias_src = ColumnDataSource({"group": [], "bias": []})
    mae_fig = figure(title="Test MAE per group", sizing_mode="stretch_width", height=560,
                     y_range=[], x_axis_label="MAE on test (% points)", y_axis_label="group")
    mae_fig.hbar(y="group", right="mae", height=0.7, source=mae_src, color=COLORS["data"])
    bias_fig = figure(title="Test bias per group (pred. minus measured)", sizing_mode="stretch_width",
                      height=560, y_range=[], x_axis_label="bias (% points)", y_axis_label="group")
    bias_fig.hbar(y="group", right="bias", height=0.7, source=bias_src, color=COLORS["truth"])

    def compute():
        run = storage.get("run")
        if run is None:
            status.text = error("Train a forest first.")
            return
        table = engine.breakdown(run, group.value)
        labels = [str(g) for g in table["group"]]
        mae_fig.y_range.factors = labels
        bias_fig.y_range.factors = labels
        mae_src.data = {"group": labels, "mae": table["mae"].to_numpy(float)}
        bias_src.data = {"group": labels, "bias": table["bias"].to_numpy(float)}
        status.text = ok(f"{len(labels)} groups from the test split.")

    run_btn.on_click(compute)
    compute()
    panel = control_panel(("View", [group]), ("Run", [run_btn, status]))
    layout = tab_layout(panel, [mae_fig, bias_fig],
                        intro="The average score hides groups where the model fails. Errors are computed from the test predictions only.")
    return layout, {"compute": compute, "refresh": compute}
