"""Forest overfit tab: does a forest's test accuracy fall below its training accuracy?"""
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Div, Slider
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, status_div, ok, error

TAB = {"title": "Forest overfit", "order": 4}
N_TREES = 50


def forest_overfit_tab_layout(engine, storage):
    """Build the Forest overfit tab. Returns (layout, actions)."""
    max_depth = Slider(start=1, end=20, value=20, step=1, title="Max depth", width=CONTROL_WIDTH)
    label_noise = Slider(start=0.0, end=0.4, value=0.3, step=0.05, title="Label noise", width=CONTROL_WIDTH)
    run = Button(label="Train forest", button_type="primary", width=CONTROL_WIDTH)
    status = status_div()
    scores_src = ColumnDataSource(data=dict(split=["train", "test"], accuracy=[0.0, 0.0],
                                            color=["#1f77b4", "#d62728"]))

    plot = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width", title="Forest train vs test accuracy",
                  x_range=["train", "test"], y_range=(0.0, 1.05), y_axis_label="accuracy")
    plot.vbar(x="split", top="accuracy", width=0.5, source=scores_src, color="color")

    def train():
        """Fit the forest at the chosen depth and noise, then show both accuracies."""
        try:
            depth = int(max_depth.value)
            noise = float(label_noise.value)
            engine.check_controls(100, noise, depth, N_TREES, 0)
            train_df = engine.make_train(100, noise, 0)
            test_df = engine.make_test(noise, 0)
            forest = engine.fit_forest(train_df, depth, N_TREES, 0)
            train_acc = engine.accuracy(forest, train_df, True)
            test_acc = engine.accuracy(forest, test_df, True)
            scores_src.data = dict(split=["train", "test"], accuracy=[train_acc, test_acc],
                                   color=["#1f77b4", "#d62728"])
            status.text = ok(f"Forest train {train_acc:.3f}, test {test_acc:.3f}, gap {train_acc - test_acc:.3f}.")
        except ValueError as exc:
            status.text = error(str(exc))

    def refresh():
        """Refit with current controls; used when the tab opens."""
        train()

    run.on_click(train)
    for widget in (max_depth, label_noise):
        widget.on_change("value_throttled", lambda attr, old, new: refresh())

    controls = column(
        Div(text="<p>Push deep trees on noisy data and compare train with test accuracy.</p>", width=CONTROL_WIDTH),
        max_depth, label_noise, run, status,
        width=CONTROL_WIDTH + 20,
    )
    layout = row(controls, plot, sizing_mode="stretch_width")
    return layout, {"train": train, "refresh": refresh}
