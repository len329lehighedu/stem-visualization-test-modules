"""Regression tab: train and compare parity plots, coefficients or importances."""
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, MultiSelect, Select, Slider
from bokeh.plotting import figure

from engine.features import DEFAULT_FEATURES, OPERATING_FEATURES, CATALYST_FEATURES, TARGETS, \
    leakage_columns
from engine.regression import train_regressor
from ._helpers import status_div, set_status


def _parity(title, color):
    src = ColumnDataSource(data=dict(actual=[], predicted=[]))
    fig = figure(height=360, width=420, title=title, tools="pan,wheel_zoom,reset,save")
    fig.scatter("actual", "predicted", source=src, size=5, alpha=0.6, color=color)
    fig.line([0, 1], [0, 1], line_dash="dashed", color="grey")
    return fig, src


def regression_tab_layout(frame, storage):
    """Build the Regression tab.

    Returns (layout, actions); actions['train'] fits inline and stores the result.
    """
    numeric = [c for c in frame.columns if c != "Name" and c not in TARGETS]
    feature_options = [c for c in numeric if c in OPERATING_FEATURES or c in CATALYST_FEATURES]
    target = Select(title="Target", value="C2y", options=TARGETS, width=300)
    features = MultiSelect(title="Input features", value=list(DEFAULT_FEATURES),
                           options=feature_options, size=8, width=300)
    model = Select(title="Model", value="random_forest",
                   options=["linear", "poly2", "poly3", "random_forest"], width=300)
    split = Select(title="Split", value="random", options=["random", "by_catalyst"], width=300)
    seed = Slider(start=0, end=9999, value=42, step=1, title="Seed", width=300)
    test_fraction = Slider(start=0.1, end=0.5, value=0.2, step=0.05,
                           title="Test fraction", width=300)
    button = Button(label="Train", button_type="primary", width=300)
    status = status_div("")

    fig_tr, src_tr = _parity("Train: predicted vs actual", "#2b6cb0")
    fig_te, src_te = _parity("Test: predicted vs actual", "#c05621")
    imp_src = ColumnDataSource(data=dict(feature=[], value=[]))
    imp = figure(height=360, width=520, title="Coefficients or feature importances",
                 x_range=[], tools="save")
    imp.vbar(x="feature", top="value", width=0.6, source=imp_src, color="#2f855a")
    imp.xaxis.major_label_orientation = 0.8

    def refresh():
        selected = list(features.value)
        if target.value in selected:
            selected = [f for f in selected if f != target.value]
        leak = [f for f in selected if f in leakage_columns(target.value)]
        if leak:
            selected = [f for f in selected if f not in leak]
        try:
            res = train_regressor(frame, target.value, selected, model.value,
                                  int(seed.value), float(test_fraction.value), split.value)
        except ValueError as exc:
            set_status(status, str(exc), ok=False)
            return
        storage["latest_regression"] = res
        msg = (f"Trained {res.model_name} ({res.split} split) on {res.n_train} train / "
               f"{res.n_test} test rows. Test R2 {res.r2_test:.3f}, RMSE {res.rmse_test:.3f}.")
        if leak:
            msg += f" Removed leaking features: {', '.join(leak)}."
        set_status(status, msg)
        src_tr.data = dict(actual=res.y_train, predicted=res.pred_train)
        src_te.data = dict(actual=res.y_test, predicted=res.pred_test)
        fig_tr.title.text = f"Train: R2 {res.r2_train:.3f}, RMSE {res.rmse_train:.3f}"
        fig_te.title.text = f"Test: R2 {res.r2_test:.3f}, RMSE {res.rmse_test:.3f}"
        names = list(res.importances.keys())
        imp.x_range.factors = names
        imp_src.data = dict(feature=names, value=list(res.importances.values()))

    button.on_click(lambda: refresh())
    controls = column(target, features, model, split, seed, test_fraction, button,
                      status, width=320)
    plots = row(fig_tr, fig_te)
    layout = row(controls, column(plots, imp), sizing_mode="stretch_width")
    return layout, {"train": refresh}
