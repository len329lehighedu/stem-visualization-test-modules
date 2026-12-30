"""Kernels tab: ring data under linear and RBF, lifted view and kernel accuracy."""
import numpy as np
from bokeh.models import ColumnDataSource, Select, Slider, Toggle, Span
from bokeh.plotting import figure
from bokeh.transform import factor_cmap

from module_theme import (COLORS, PALETTE, control_panel, draw_model, draw_points, facts_table,
                          error, ok, status_div, tab_layout)
from engine.data import generate
from engine.lift import lift_ring
from engine.model import Engine
from tabs.boundary_tab import _contour_data, draw_contours

TAB = {"id": "kernels", "title": "Kernels", "order": 3}
CLASSES = ["-1", "+1"]


def kernels_tab_layout(engine, storage):
    """Build the Kernels tab; return (layout, actions)."""
    kernel = Select(title="Kernel", value="rbf", options=["linear", "rbf"])
    c = Slider(title="C = 1.00 (log10 C = 0)", start=-2, end=2, value=0, step=1)
    gamma = Slider(title="gamma = 1.00 (RBF width, log10 gamma = 0)", start=-2, end=2, value=0, step=1)
    lift_view = Toggle(label="Show lifted view z = x1² + x2²", active=False)
    status = status_div()
    facts = facts_table({"linear test accuracy": "not fitted", "RBF test accuracy": "not fitted"})

    src_pts = ColumnDataSource(dict(x1=[], x2=[], label=[]))
    src_bound = ColumnDataSource(dict(x=[], y=[]))
    src_upper = ColumnDataSource(dict(x=[], y=[]))
    src_lower = ColumnDataSource(dict(x=[], y=[]))
    src_bars = ColumnDataSource(dict(kernel=["linear", "rbf"], accuracy=[0.0, 0.0]))
    src_lift = ColumnDataSource(dict(x1=[], z=[], label=[]))

    p = figure(title="Ring data: decision boundary", sizing_mode="stretch_width", height=520, x_range=(-4, 4),
               y_range=(-4, 4), x_axis_label="x1 (arbitrary units)",
               y_axis_label="x2 (arbitrary units)", tools="pan,wheel_zoom,reset")
    draw_points(p, src_pts, "x1", "x2", "points", color=factor_cmap("label", PALETTE, CLASSES))
    draw_contours(p, src_bound, src_upper, src_lower)

    bars = figure(title="Test accuracy by kernel", width=360, height=260,
                  x_range=["linear", "rbf"], y_range=(0, 1.05))
    bars.vbar(x="kernel", top="accuracy", width=0.5, source=src_bars, color=COLORS["data"])
    bars.yaxis.axis_label = "test accuracy"

    # Lifted view: horizontal axis x1, vertical axis z = x1² + x2². The rings separate
    # by a horizontal cut at a level between the inner and outer ring's z values.
    # The title sits above the plot; the legend goes below the plot so it never covers the title.
    lift = figure(title="Lifted view: z = x1² + x2² (illustrative)", sizing_mode="stretch_width", height=420,
                  x_axis_label="x1", y_axis_label="z = x1² + x2²")
    draw_points(lift, src_lift, "x1", "z", "points", color=factor_cmap("label", PALETTE, CLASSES))
    lift.legend.location = "bottom_right"
    cut = Span(location=0.0, dimension="width", line_color=COLORS["truth"], line_dash="dashed", line_width=2)
    lift.add_layout(cut)

    split_cache = {}

    def get_split():
        if "ring" not in split_cache:
            data = generate("ring", 1.0, seed=0)
            split_cache["ring"] = Engine().make_split(data, 0.3, seed=0)
        return split_cache["ring"]

    def draw(model, split):
        x, y = split["x"], split["label"]
        names = np.where(y > 0, "+1", "-1").tolist()
        src_pts.data = dict(x1=x[:, 0], x2=x[:, 1], label=names)
        grid = engine.decision_grid(model)
        gx, gy = np.meshgrid(grid["x1"], grid["x2"])
        src_bound.data = _contour_data(gx, gy, grid["f"], 0.0)
        src_upper.data = _contour_data(gx, gy, grid["f"], 1.0)
        src_lower.data = _contour_data(gx, gy, grid["f"], -1.0)
        z = lift_ring(x[:, 0], x[:, 1])
        src_lift.data = dict(x1=x[:, 0], z=z, label=names)
        # Cut halfway between the mean z of the two classes: a flat plane in z separates them.
        if np.any(y > 0) and np.any(y < 0):
            cut.location = float((z[y > 0].mean() + z[y < 0].mean()) / 2.0)

    def update_labels():
        c.title = f"C = {10.0 ** c.value:.2f} (log10 C = {c.value:g})"
        gamma.title = f"gamma = {10.0 ** gamma.value:.2f} (RBF width, log10 gamma = {gamma.value:g})"

    def fit():
        update_labels()
        split = get_split()
        try:
            model = engine.fit(split, kernel.value, 10.0 ** c.value, 10.0 ** gamma.value)
            lin = engine.fit(split, "linear", 10.0 ** c.value, 1.0)
            rbf = engine.fit(split, "rbf", 10.0 ** c.value, 10.0 ** gamma.value)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        draw(model, split)
        src_bars.data = dict(kernel=["linear", "rbf"],
                             accuracy=[lin["test_accuracy"], rbf["test_accuracy"]])
        facts.source.data = {"item": ["linear test accuracy", "RBF test accuracy"],
                             "value": [lin["test_accuracy"], rbf["test_accuracy"]]}
        status.text = ok(f"linear test accuracy {lin['test_accuracy']:.3f}; "
                         f"RBF test accuracy {rbf['test_accuracy']:.3f}")

    def refresh():
        fit()

    kernel.on_change("value", lambda attr, old, new: fit())
    c.on_change("value", lambda attr, old, new: fit())
    gamma.on_change("value", lambda attr, old, new: fit())
    lift_view.on_change("active", lambda attr, old, new: setattr(lift, "visible", new))

    fit()
    lift.visible = lift_view.active
    panel = control_panel(("Model", [kernel, c, gamma]), ("View", [lift_view]), ("Run", [status]))
    layout = tab_layout(panel, [p, bars, lift], facts,
                        intro="On ring data a straight line cannot separate the two classes. Switch "
                              "to RBF to let the boundary bend, change gamma to see islands form, and "
                              "view the lifted ring; the lift is an illustration, not the RBF map.")
    return layout, {"fit": fit, "refresh": refresh}
