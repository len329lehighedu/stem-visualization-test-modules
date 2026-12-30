"""Margin and C tab: boundary and margin for C, plus margin width and training accuracy over C."""
import numpy as np
from bokeh.models import ColumnDataSource, Button, Select, Slider
from bokeh.plotting import figure
from bokeh.transform import factor_cmap

from module_theme import (COLORS, PALETTE, control_panel, draw_model, draw_points, facts_table,
                          error, ok, status_div, tab_layout)
from engine.data import generate
from engine.model import Engine
from tabs.boundary_tab import _contour_data, draw_contours

TAB = {"id": "margin_c", "title": "Margin and C", "order": 2}
C_VALUES = (0.01, 0.1, 1.0, 10.0, 100.0)
CLASSES = ["-1", "+1"]


def margin_c_tab_layout(engine, storage):
    """Build the Margin and C tab; return (layout, actions)."""
    dataset = Select(title="Dataset", value="overlap", options=["easy", "overlap", "ring"])
    c = Slider(title="C = 1.00 (log10 C = 0)", start=-2, end=2, value=0, step=1)
    fit_btn = Button(label="Refit", button_type="primary")
    status = status_div()
    facts = facts_table({"margin width": "not fitted", "support vectors": "not fitted",
                         "train accuracy": "not fitted"})

    src_pts = ColumnDataSource(dict(x1=[], x2=[], label=[]))
    src_sv = ColumnDataSource(dict(x1=[], x2=[]))
    src_bound = ColumnDataSource(dict(x=[], y=[]))
    src_upper = ColumnDataSource(dict(x=[], y=[]))
    src_lower = ColumnDataSource(dict(x=[], y=[]))
    src_curve = ColumnDataSource(dict(c=[], margin=[], train=[]))

    p = figure(title="Margin for the chosen C", sizing_mode="stretch_width", height=520, x_range=(-4, 4),
               y_range=(-4, 4), x_axis_label="x1 (arbitrary units)",
               y_axis_label="x2 (arbitrary units)", tools="pan,wheel_zoom,reset")
    # Colour by class (label) so the overlap C trades off is readable; the legend names both classes.
    draw_points(p, src_pts, "x1", "x2", "points", color=factor_cmap("label", PALETTE, CLASSES))
    p.scatter("x1", "x2", source=src_sv, size=16, fill_alpha=0, line_color="black",
              line_width=2, legend_label="support vectors")
    draw_contours(p, src_bound, src_upper, src_lower)

    curve = figure(title="Margin width over C", sizing_mode="stretch_width", height=300,
                   x_axis_type="log", x_axis_label="C (log scale)",
                   y_axis_label="margin width 2/||w||")
    curve.line("c", "margin", source=src_curve, line_color=COLORS["data"])
    curve.scatter("c", "margin", source=src_curve, color=COLORS["data"], size=8)
    curve.legend.location = "top_left"

    accuracy = figure(title="Train accuracy over C", sizing_mode="stretch_width", height=300,
                      x_axis_type="log", x_axis_label="C (log scale)",
                      y_axis_label="train accuracy", y_range=(0.8, 1.0))
    accuracy.line("c", "train", source=src_curve, line_color=COLORS["truth"])
    accuracy.scatter("c", "train", source=src_curve, color=COLORS["truth"], size=8)

    split_cache = {}

    def get_split():
        key = dataset.value
        if key not in split_cache:
            data = generate(dataset.value, 1.0, seed=0)
            split_cache[key] = Engine().make_split(data, 0.3, seed=0)
        return split_cache[key]

    def update_label():
        c.title = f"C = {10.0 ** c.value:.2f} (log10 C = {c.value:g})"

    def draw(model, split):
        x, y = split["x"], split["label"]
        src_pts.data = dict(x1=x[:, 0], x2=x[:, 1], label=np.where(y > 0, "+1", "-1").tolist())
        sv = split["x"][model["support_indices"]]
        src_sv.data = dict(x1=sv[:, 0], x2=sv[:, 1])
        grid = engine.decision_grid(model)
        gx, gy = np.meshgrid(grid["x1"], grid["x2"])
        src_bound.data = _contour_data(gx, gy, grid["f"], 0.0)
        src_upper.data = _contour_data(gx, gy, grid["f"], 1.0)
        src_lower.data = _contour_data(gx, gy, grid["f"], -1.0)
        facts.source.data = {"item": ["margin width", "support vectors", "train accuracy"],
                             "value": [model["margin_width"], model["support_count"],
                                       model["train_accuracy"]]}

    def curve_data(split):
        rows = {"c": [], "margin": [], "train": []}
        for cv in C_VALUES:
            m = engine.fit(split, "linear", cv, 1.0)
            rows["c"].append(cv)
            rows["margin"].append(m["margin_width"])
            rows["train"].append(m["train_accuracy"])
        return rows

    def fit():
        update_label()
        split = get_split()
        try:
            model = engine.fit(split, "linear", 10.0 ** c.value, 1.0)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        draw(model, split)
        src_curve.data = curve_data(split)
        status.text = ok(f"margin width {model['margin_width']:.3f}; "
                         f"support vectors {model['support_count']}; "
                         f"train accuracy {model['train_accuracy']:.3f}")

    def refresh():
        fit()

    dataset.on_change("value", lambda attr, old, new: fit())
    c.on_change("value", lambda attr, old, new: fit())
    fit_btn.on_click(fit)

    fit()
    panel = control_panel(("Data", [dataset]), ("Model", [c]), ("Run", [fit_btn, status]))
    layout = tab_layout(panel, [p, [curve, accuracy]], facts,
                        intro="Slide C and watch the margin and the support vectors. On overlapping "
                              "data, a small C accepts some mistakes for a wide margin; a large C fits "
                              "the training points tightly.")
    return layout, {"fit": fit, "refresh": refresh}
