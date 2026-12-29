"""Penalty tab: ridge or lasso coefficients as the penalty strength changes."""

from bokeh.layouts import column, row
from bokeh.models import (Button, ColumnDataSource, DataTable, FactorRange,
                          NumberFormatter, Select, Slider, TableColumn)
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, status_div, ok, error, section_label
from engine.data import ALL_FEATURES

TAB = {"id": "penalty", "title": "Penalty", "order": 2}


def penalty_tab_layout(engine, storage):
    """Build the Penalty tab; returns (layout, actions)."""
    status = status_div()
    penalty = Select(title="Penalty", value="ridge", options=["ridge", "lasso"],
                     width=CONTROL_WIDTH)
    log_lambda = Slider(start=-3.0, end=6.0, value=1.0, step=0.1,
                        title="log10 lambda", width=CONTROL_WIDTH)
    standardize = Select(title="Standardize features", value="True",
                         options=["True", "False"], width=CONTROL_WIDTH)
    fit_button = Button(label="Fit model", button_type="primary", width=CONTROL_WIDTH)

    src_bars = ColumnDataSource(data=dict(feature=[], value=[]))
    src_table = ColumnDataSource(data=dict(feature=[], dollars=[]))

    plot = figure(x_range=FactorRange(), height=MAIN_HEIGHT, sizing_mode="stretch_width",
                  title="Coefficients at this penalty strength (standardized units)",
                  y_axis_label="coefficient in dollars per unit")
    plot.vbar(x="feature", top="value", source=src_bars, width=0.7, color="#1f77b4")
    plot.xaxis.major_label_orientation = 0.6

    table = DataTable(source=src_table, width=CONTROL_WIDTH * 2, height=DIAGNOSTIC_HEIGHT,
                      columns=[
                          TableColumn(field="feature", title="Feature"),
                          TableColumn(field="dollars", title="Dollars per unit",
                                      formatter=NumberFormatter(format="0.000")),
                      ])

    def _config():
        return {"penalty_type": penalty.value, "log10_lambda": float(log_lambda.value),
                "poly_degree": 1, "selected_features": ALL_FEATURES,
                "standardize": standardize.value == "True", "add_duplicate": False,
                "test_fraction": 0.3, "random_seed": 0}

    def refresh():
        """Fit at the current controls and redraw bars and the table."""
        try:
            run = engine.fit(_config())
        except ValueError as exc:
            status.text = error(str(exc))
            return
        names = run["features"]
        dollars = run["coef_dollars"]
        src_bars.data = dict(feature=names, value=dollars)
        plot.x_range.factors = list(names)
        src_table.data = dict(feature=names, dollars=dollars)
        status.text = ok(f"Fitted {penalty.value} at log10 lambda {log_lambda.value:.2f}.")

    def fit_penalty():
        refresh()

    penalty.on_change("value", lambda attr, old, new: refresh())
    log_lambda.on_change("value", lambda attr, old, new: refresh())
    standardize.on_change("value", lambda attr, old, new: refresh())
    fit_button.on_click(fit_penalty)

    controls = column(section_label("Penalty"), penalty, log_lambda, standardize,
                      fit_button, status, width=CONTROL_WIDTH + 20)
    main = column(plot, section_label("Dollar meaning"), table, sizing_mode="stretch_width")
    layout = row(controls, main, sizing_mode="stretch_width")
    actions = {"fit_penalty": fit_penalty, "refresh": refresh}
    refresh()
    return layout, actions
