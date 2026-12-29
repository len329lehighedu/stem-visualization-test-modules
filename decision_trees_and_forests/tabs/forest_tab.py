"""Forest tab: single tree vs forest boundaries side by side, with a peek at one tree."""
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Div, Slider
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, DIAGNOSTIC_HEIGHT, MAIN_HEIGHT, section_label, status_div, ok, error

TAB = {"title": "Forest", "order": 2}
GRID = 200
PALETTE = ["#f4c7a1", "#a9d1f0"]
DEFAULT_TREES = 200
TREE_DEPTH = 12
FOREST_DEPTH = 6


def _image_data(labels, xx, yy):
    """Column data for a boundary image drawn over the grid extent."""
    return dict(image=[labels.astype(float)], x=[xx.min()], y=[yy.min()],
                dw=[xx.max() - xx.min()], dh=[yy.max() - yy.min()])


def _empty():
    return dict(image=[], x=[], y=[], dw=[], dh=[])


def forest_tab_layout(engine, storage):
    """Build the Forest tab. Returns (layout, actions).

    The single tree uses the depth slider (deep, to show jagged boundaries);
    the forest uses a shallower depth so its averaged vote is visibly smoother.
    """
    max_depth = Slider(start=1, end=20, value=TREE_DEPTH, step=1, title="Max depth (single tree)", width=CONTROL_WIDTH)
    forest_depth = Slider(start=1, end=20, value=FOREST_DEPTH, step=1, title="Max depth (forest)", width=CONTROL_WIDTH)
    n_trees = Slider(start=1, end=200, value=DEFAULT_TREES, step=1, title="Number of trees", width=CONTROL_WIDTH)
    inspected = Slider(start=0, end=DEFAULT_TREES - 1, value=0, step=1, title="Inspect tree", width=CONTROL_WIDTH)
    run = Button(label="Train", button_type="primary", width=CONTROL_WIDTH)
    status = status_div()

    tree_src = ColumnDataSource(data=_empty())
    forest_src = ColumnDataSource(data=_empty())
    peek_src = ColumnDataSource(data=_empty())

    def boundary_plot(title, source, height):
        p = figure(height=height, sizing_mode="stretch_width", title=title,
                   x_axis_label="x1", y_axis_label="x2", min_border_left=70)
        p.image(image="image", x="x", y="y", dw="dw", dh="dh", palette=PALETTE, source=source)
        return p

    tree_plot = boundary_plot("Single deep tree", tree_src, MAIN_HEIGHT)
    forest_plot = boundary_plot("Forest (hard vote)", forest_src, MAIN_HEIGHT)
    peek_plot = boundary_plot("One tree inside the forest", peek_src, DIAGNOSTIC_HEIGHT)

    def train():
        """Fit tree and forest on the same data and draw both boundaries and the peek tree."""
        try:
            tree_depth = int(max_depth.value)
            f_depth = int(forest_depth.value)
            trees = int(n_trees.value)
            inspect = int(inspected.value)
            inspected.end = max(trees - 1, 0)
            engine.check_controls(100, 0.15, max(tree_depth, f_depth), trees, min(inspect, trees - 1))
            train_df = engine.make_train(100, 0.15, 0)
            tree = engine.fit_tree(train_df, tree_depth, 0)
            forest = engine.fit_forest(train_df, f_depth, trees, 0)
            xx, yy, pts = engine.grid(GRID, train_df)
            tree_src.data = _image_data(engine.predict_labels(tree, pts, False).reshape(xx.shape), xx, yy)
            forest_src.data = _image_data(engine.hard_vote(forest, pts).reshape(xx.shape), xx, yy)
            member = forest.estimators_[min(inspect, trees - 1)]
            peek_src.data = _image_data(member.predict(pts).reshape(xx.shape), xx, yy)
            status.text = ok(f"Tree depth {tree_depth}; forest of {trees} trees at depth {f_depth} trained.")
        except ValueError as exc:
            status.text = error(str(exc))

    def refresh():
        """Redraw with current controls; used when the tab opens."""
        train()

    run.on_click(train)
    for widget in (max_depth, forest_depth, n_trees, inspected):
        widget.on_change("value_throttled", lambda attr, old, new: refresh())

    controls = column(
        Div(text="<p>Compare the single tree and the forest on the same data.</p>", width=CONTROL_WIDTH),
        max_depth, forest_depth, n_trees, inspected, run, status,
        width=CONTROL_WIDTH + 20,
    )
    layout = row(
        controls,
        column(
            row(tree_plot, forest_plot, sizing_mode="stretch_width"),
            section_label("Peek inside the forest"),
            peek_plot,
            sizing_mode="stretch_width",
        ),
        sizing_mode="stretch_width",
    )
    return layout, {"train": train, "refresh": refresh}
