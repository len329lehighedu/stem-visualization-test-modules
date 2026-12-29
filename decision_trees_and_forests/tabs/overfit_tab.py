"""Overfit tab: single tree boundary and depth curve."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Div, Slider
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, DIAGNOSTIC_HEIGHT, MAIN_HEIGHT, section_label, status_div, ok, error

TAB = {"title": "Overfit", "order": 1}
GRID = 200


def overfit_tab_layout(engine, storage):
    """Build the Overfit tab. Returns (layout, actions)."""
    max_depth = Slider(start=1, end=20, value=4, step=1, title="Max depth", width=CONTROL_WIDTH)
    label_noise = Slider(start=0.0, end=0.4, value=0.15, step=0.05, title="Label noise", width=CONTROL_WIDTH)
    n_points = Slider(start=30, end=500, value=100, step=1, title="Number of points", width=CONTROL_WIDTH)
    run = Button(label="Train tree", button_type="primary", width=CONTROL_WIDTH)
    status = status_div()

    boundary_src = ColumnDataSource(data=dict(image=[], x=[], y=[], dw=[], dh=[]))
    truth_src = ColumnDataSource(data=dict(x=[], y=[], label=[]))
    curve_src = ColumnDataSource(data=dict(depth=[], train=[], test=[]))

    main = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width", title="Single tree decision boundary",
                  x_axis_label="x1", y_axis_label="x2")
    main.image(image="image", x="x", y="y", dw="dw", dh="dh", palette=["#f4c7a1", "#a9d1f0"], source=boundary_src)
    main.scatter("x", "y", source=truth_src, size=5, color="#333333", alpha=0.6,
                 legend_label="training points")

    diag = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width", title="Accuracy by depth",
                  x_axis_label="max depth", y_axis_label="accuracy", y_range=(0.0, 1.05))
    diag.line("depth", "train", source=curve_src, color="#1f77b4", legend_label="train")
    diag.line("depth", "test", source=curve_src, color="#d62728", legend_label="test")

    def train():
        """Fit the single tree at the chosen depth and redraw both plots."""
        try:
            depth = int(max_depth.value)
            noise = float(label_noise.value)
            npts = int(n_points.value)
            engine.check_controls(npts, noise, depth, 1, 0)
            train_df = engine.make_train(npts, noise, 0)
            test_df = engine.make_test(noise, 0)
            tree = engine.fit_tree(train_df, depth, 0)
            xx, yy, pts = engine.grid(GRID, train_df)
            labels = engine.predict_labels(tree, pts, False).reshape(xx.shape)
            boundary_src.data = dict(
                image=[labels.astype(float)], x=[xx.min()], y=[yy.min()],
                dw=[xx.max() - xx.min()], dh=[yy.max() - yy.min()],
            )
            truth_src.data = dict(x=train_df["x1"].tolist(), y=train_df["x2"].tolist(),
                                  label=train_df["label"].tolist())
            curve = engine.depth_curve(train_df, test_df, engine.depths, 0)
            curve_src.data = dict(depth=curve["max_depth"].tolist(),
                                  train=curve["train_acc"].tolist(),
                                  test=curve["test_acc"].tolist())
            status.text = ok(f"Depth {depth}: train {accuracy_text(tree, train_df, engine)}, "
                             f"test {accuracy_text(tree, test_df, engine)}.")
        except ValueError as exc:
            boundary_src.data = dict(image=[], x=[], y=[], dw=[], dh=[])
            curve_src.data = dict(depth=[], train=[], test=[])
            status.text = error(str(exc))

    def refresh():
        """Redraw with current controls; used when the tab opens."""
        train()

    run.on_click(train)
    for widget in (max_depth, label_noise, n_points):
        widget.on_change("value_throttled", lambda attr, old, new: refresh())

    controls = column(
        Div(text="<p>Drag max depth and watch the boundary and accuracy curves.</p>", width=CONTROL_WIDTH),
        max_depth, label_noise, n_points, run, status,
        width=CONTROL_WIDTH + 20,
    )
    layout = row(
        controls,
        column(main, section_label("Accuracy by depth"), diag, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    return layout, {"train": train, "refresh": refresh}


def accuracy_text(model, df, engine):
    """Accuracy formatted to three decimals for the status line."""
    return f"{engine.accuracy(model, df, False):.3f}"
