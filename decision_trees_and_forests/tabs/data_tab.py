"""Data tab: gap versus label noise and variance of tree versus forest across redraws."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Div, Slider
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, DIAGNOSTIC_HEIGHT, MAIN_HEIGHT, section_label, status_div, ok, error

TAB = {"title": "Data", "order": 3}
NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4]
DEEP = 20
VAR_DEPTH = 12
VAR_TREES = 50
# Left margin keeps tick labels and the y-axis label clear of the control column.
PLOT_MARGIN = (10, 20, 10, 70)


def data_tab_layout(engine, storage):
    """Build the Data tab. Returns (layout, actions) with redraw and refresh."""
    label_noise = Slider(start=0.0, end=0.4, value=0.15, step=0.05, title="Label noise", width=CONTROL_WIDTH)
    n_points = Slider(start=30, end=500, value=100, step=1, title="Number of points", width=CONTROL_WIDTH)
    redraw = Button(label="Draw a new training set", button_type="primary", width=CONTROL_WIDTH)
    status = status_div()
    draw = {"index": 0}

    gap_src = ColumnDataSource(data=dict(noise=[], gap=[]))
    var_src = ColumnDataSource(data=dict(model=["tree", "forest"], variance=[0.0, 0.0],
                                         color=["#d62728", "#2ca02c"]))

    gap_plot = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width", title="Deep tree train/test gap by label noise",
                      x_axis_label="label noise", y_axis_label="train - test accuracy",
                      min_border_left=70, margin=PLOT_MARGIN)
    gap_plot.line("noise", "gap", source=gap_src, color="#1f77b4", legend_label="deep tree")
    gap_plot.scatter("noise", "gap", source=gap_src, size=8, color="#1f77b4")
    # Legend below the plot so it never covers a data point.
    gap_plot.legend.location = "bottom_left"
    gap_plot.add_layout(gap_plot.legend[0], "below")

    var_plot = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width", title="Prediction variance across draws",
                      x_range=["tree", "forest"], y_axis_label="mean p(1-p)",
                      min_border_left=70, margin=PLOT_MARGIN)
    var_plot.vbar(x="model", top="variance", width=0.5, source=var_src, color="color")

    def compute():
        """Recompute the gap curve and the variance bars for the current draw index."""
        try:
            noise = float(label_noise.value)
            npts = int(n_points.value)
            engine.check_controls(npts, noise, DEEP, 1, 0)
            seed = draw["index"]
            test_df = engine.make_test(noise, seed)
            gaps = []
            for level in NOISE_LEVELS:
                train_df = engine.make_train(npts, level, seed)
                tree = engine.fit_tree(train_df, DEEP, seed)
                gaps.append(engine.gap(tree, train_df, engine.make_test(level, seed), False))
            gap_src.data = dict(noise=NOISE_LEVELS, gap=gaps)

            frames = [engine.make_train(npts, noise, seed + k) for k in range(engine.variance_draws)]
            _, _, pts = engine.grid(engine.variance_grid, frames[0])
            tree_var = float(np.mean(engine.prediction_variance(frames, pts, "tree", VAR_DEPTH, VAR_TREES)))
            forest_var = float(np.mean(engine.prediction_variance(frames, pts, "forest", VAR_DEPTH, VAR_TREES)))
            var_src.data = dict(model=["tree", "forest"], variance=[tree_var, forest_var],
                                color=["#d62728", "#2ca02c"])
            status.text = ok(f"Draw {seed}: tree variance {tree_var:.3f}, forest variance {forest_var:.3f}.")
        except ValueError as exc:
            status.text = error(str(exc))

    def redraw_action():
        """Advance the draw index, then recompute."""
        draw["index"] = draw["index"] + 1
        compute()

    def refresh():
        """Recompute at the current draw index; used when the tab opens."""
        compute()

    redraw.on_click(redraw_action)
    for widget in (label_noise, n_points):
        widget.on_change("value_throttled", lambda attr, old, new: refresh())

    controls = column(
        Div(text="<p>Change label noise and points, then redraw the training set.</p>", width=CONTROL_WIDTH),
        label_noise, n_points, redraw, status,
        width=CONTROL_WIDTH + 20,
    )
    layout = row(
        controls,
        column(gap_plot, section_label("Which model varies more across draws?"), var_plot,
               sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    return layout, {"redraw": redraw_action, "refresh": refresh}
