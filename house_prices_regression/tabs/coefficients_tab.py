"""Coefficients tab: ridge and lasso paths side by side and a dollars-per-unit table."""

from bokeh.layouts import column, row
from bokeh.models import (Button, ColumnDataSource, DataTable, NumberFormatter,
                          Select, TableColumn)
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, status_div, ok, error, section_label
from engine.data import ALL_FEATURES

TAB = {"id": "coefficients", "title": "Coefficients", "order": 4}

PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
           "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]


def coefficients_tab_layout(engine, storage):
    """Build the Coefficients tab; returns (layout, actions)."""
    status = status_div()
    duplicate = Select(title="Add near-duplicate size column", value="False",
                       options=["False", "True"], width=CONTROL_WIDTH)
    standardize = Select(title="Standardize features", value="True",
                         options=["True", "False"], width=CONTROL_WIDTH)
    compute = Button(label="Compute paths", button_type="primary", width=CONTROL_WIDTH)

    src_ridge = {}
    src_lasso = {}
    fig_ridge = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width",
                       title="Ridge path", x_axis_label="log10 lambda",
                       y_axis_label="coefficient in dollars per unit")
    fig_lasso = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width",
                       title="Lasso path", x_axis_label="log10 lambda",
                       y_axis_label="coefficient in dollars per unit")
    src_table = ColumnDataSource(data=dict(feature=[], ridge=[], lasso=[]))
    table = DataTable(source=src_table, width=CONTROL_WIDTH * 3, height=DIAGNOSTIC_HEIGHT,
                      columns=[
                          TableColumn(field="feature", title="Feature"),
                          TableColumn(field="ridge", title="Ridge dollars per unit",
                                      formatter=NumberFormatter(format="0.000")),
                          TableColumn(field="lasso", title="Lasso dollars per unit",
                                      formatter=NumberFormatter(format="0.000")),
                      ])

    def _config():
        return {"selected_features": ALL_FEATURES,
                "poly_degree": 1,
                "standardize": standardize.value == "True",
                "add_duplicate": duplicate.value == "True",
                "test_fraction": 0.3, "random_seed": 0}

    def refresh():
        """Recompute both paths and redraw the two path plots and the table."""
        try:
            paths = engine.paths(_config())
        except ValueError as exc:
            status.text = error(str(exc))
            return
        x = paths["log10_lambda"]
        names = paths["names"]
        for fig, store, key in ((fig_ridge, src_ridge, "ridge"), (fig_lasso, src_lasso, "lasso")):
            fig.renderers = []
            for i, name in enumerate(names):
                src = ColumnDataSource(data=dict(x=x, y=paths[key][:, i]))
                store[name] = src
                fig.line("x", "y", source=src, line_width=2, color=PALETTE[i % len(PALETTE)],
                         legend_label=name)
            fig.legend.location = "bottom_left"
            fig.legend.click_policy = "hide"
        mid = len(x) // 2
        src_table.data = dict(feature=names,
                              ridge=paths["ridge"][mid],
                              lasso=paths["lasso"][mid])
        status.text = ok(f"Paths computed over {len(x)} lambdas; table shows log10 lambda {x[mid]:.2f}.")

    def compute_paths():
        refresh()

    duplicate.on_change("value", lambda attr, old, new: refresh())
    standardize.on_change("value", lambda attr, old, new: refresh())
    compute.on_click(compute_paths)

    controls = column(section_label("Paths"), duplicate, standardize, compute, status,
                      width=CONTROL_WIDTH + 20)
    plots = row(fig_ridge, fig_lasso, sizing_mode="stretch_width")
    main = column(plots, section_label("Dollars per unit"), table, sizing_mode="stretch_width")
    layout = row(controls, main, sizing_mode="stretch_width")
    actions = {"compute_paths": compute_paths, "refresh": refresh}
    refresh()
    return layout, actions
