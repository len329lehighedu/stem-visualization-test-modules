"""Overfit tab: polynomial degree, penalty, and train versus test error."""

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Select, Slider
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, status_div, ok, error, section_label
from engine.data import ALL_FEATURES
from engine.model import split_mask

TAB = {"id": "polynomial_errors", "title": "Overfit", "order": 3}


def polynomial_errors_tab_layout(engine, storage):
    """Build the Overfit tab; returns (layout, actions)."""
    status = status_div()
    degree = Slider(start=1, end=10, value=1, step=1, title="Polynomial degree",
                    width=CONTROL_WIDTH)
    penalty = Select(title="Penalty", value="ridge", options=["ridge", "lasso"],
                     width=CONTROL_WIDTH)
    log_lambda = Slider(start=-3.0, end=6.0, value=1.0, step=0.1,
                        title="log10 lambda", width=CONTROL_WIDTH)
    duplicate = Select(title="Add near-duplicate size column", value="False",
                       options=["False", "True"], width=CONTROL_WIDTH)
    fit_button = Button(label="Fit", button_type="primary", width=CONTROL_WIDTH)

    src_train = ColumnDataSource(data=dict(x=[], y=[]))
    src_test = ColumnDataSource(data=dict(x=[], y=[]))
    src_curve = ColumnDataSource(data=dict(x=[], y=[]))
    src_err = ColumnDataSource(data=dict(lam=[], train=[], test=[]))

    plot = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width",
                  title="Fitted curve against train and test houses",
                  x_axis_label="sqft (square feet)", y_axis_label="price_usd (US dollars)")
    plot.scatter("x", "y", source=src_train, size=7, color="#1f77b4", legend_label="train houses")
    plot.scatter("x", "y", source=src_test, size=7, marker="triangle", color="#2ca02c",
                 legend_label="test houses")
    plot.line("x", "y", source=src_curve, line_width=3, color="#d62728", legend_label="fitted curve")
    plot.legend.location = "top_left"

    err = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width", x_axis_type="linear",
                 y_axis_type="log", title="Train and test RMSE over log10 lambda",
                 x_axis_label="log10 lambda", y_axis_label="RMSE (US dollars)")
    err.line("lam", "train", source=src_err, line_width=2, color="#1f77b4", legend_label="train")
    err.line("lam", "test", source=src_err, line_width=2, color="#2ca02c", legend_label="test")
    err.legend.location = "top_right"

    def _config():
        return {"penalty_type": penalty.value, "log10_lambda": float(log_lambda.value),
                "poly_degree": int(degree.value), "selected_features": ["sqft"],
                "standardize": True, "add_duplicate": duplicate.value == "True",
                "test_fraction": 0.3, "random_seed": 0}

    def refresh():
        """Fit with the current controls and redraw curve and error plots."""
        try:
            run = engine.fit(_config())
        except ValueError as exc:
            status.text = error(str(exc))
            return
        df = engine.data
        mask = run["mask"]
        x = df["sqft"].to_numpy()
        y = df["price_usd"].to_numpy()
        src_train.data = dict(x=x[mask], y=y[mask])
        src_test.data = dict(x=x[~mask], y=y[~mask])
        grid = engine.size_grid()
        src_curve.data = dict(x=grid, y=engine.predict_curve(run, grid))
        ge = run["grid_errors"]
        src_err.data = dict(lam=ge["log10_lambda"], train=ge["train"], test=ge["test"])
        test = ge["test"]
        best = int(np.nanargmin(test))
        status.text = ok(f"Train RMSE {run['train_rmse']:,.0f}; test RMSE {run['test_rmse']:,.0f}. "
                         f"Test error minimum at log10 lambda {ge['log10_lambda'][best]:.2f}.")

    def fit_model():
        refresh()

    for w in (degree, penalty, log_lambda, duplicate):
        w.on_change("value", lambda attr, old, new: refresh())
    fit_button.on_click(fit_model)

    controls = column(section_label("Overfit"), degree, penalty, log_lambda, duplicate,
                      fit_button, status, width=CONTROL_WIDTH + 20)
    main = column(plot, section_label("Train versus test error"), err, sizing_mode="stretch_width")
    layout = row(controls, main, sizing_mode="stretch_width")
    actions = {"fit": fit_model, "refresh": refresh}
    refresh()
    return layout, actions
