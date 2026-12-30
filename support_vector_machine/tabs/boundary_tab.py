"""Boundary tab: boundary, margin, support vectors, drag, Add mode, reset and edit status."""
import numpy as np
from bokeh.models import (BooleanFilter, Button, CDSView, ColumnDataSource, PointDrawTool,
                          Select, Slider, Toggle)
from bokeh.plotting import figure
from bokeh.transform import factor_cmap

from module_theme import (COLORS, PALETTE, control_panel, draw_points, facts_table,
                          layer_switches, ok, error, status_div, tab_layout)
from engine import edit
from engine.check_input import check_capacity
from engine.model import Engine

TAB = {"id": "boundary", "title": "Boundary", "order": 1}
CLASSES = ["-1", "+1"]


def boundary_tab_layout(engine, storage):
    """Build the Boundary tab; return (layout, actions)."""
    dataset = Select(title="Dataset", value="overlap", options=["easy", "overlap", "ring"])
    kernel = Select(title="Kernel", value="linear", options=["linear", "rbf"])
    c = Slider(title="C = 1.00 (log10 C = 0)", start=-2, end=2, value=0, step=1)
    gamma = Slider(title="gamma = 1.00 (RBF only)", start=-2, end=2, value=0, step=1)
    noise = Slider(title="Noise multiplier", start=0.5, end=2, value=1, step=0.05)
    test_frac = Slider(title="Test fraction", start=0.2, end=0.5, value=0.3, step=0.05)
    add_mode = Toggle(label="Add mode", active=False)
    add_label = Select(title="Label for added points", value="+1", options=["+1", "-1"])
    reset_btn = Button(label="Reset to generated data", button_type="warning")
    status = status_div()
    facts = facts_table({"train accuracy": "not fitted", "test accuracy": "not fitted"})

    src_pts = ColumnDataSource(dict(x1=[], x2=[], label=[], role=[], sv=[]))
    src_bound = ColumnDataSource(dict(x=[], y=[]))
    src_upper = ColumnDataSource(dict(x=[], y=[]))
    src_lower = ColumnDataSource(dict(x=[], y=[]))
    src_bars = ColumnDataSource(dict(split=["train", "test"], accuracy=[0.0, 0.0]))

    p = figure(title="Boundary, margin and support vectors", sizing_mode="stretch_width", height=520,
               x_range=(-4, 4), y_range=(-4, 4), x_axis_label="x1 (arbitrary units)",
               y_axis_label="x2 (arbitrary units)", tools="pan,wheel_zoom,reset")
    class_colour = factor_cmap("label", PALETTE, CLASSES)
    pts_renderer = draw_points(p, src_pts, "x1", "x2", "points", color=class_colour)
    sv_view = CDSView(filter=BooleanFilter(booleans=[]))
    sv_renderer = p.scatter("x1", "x2", source=src_pts, view=sv_view, size=16, fill_alpha=0,
                            line_color="black", line_width=2, legend_label="support vectors")
    sv_renderer.visible = True
    draw_contours(p, src_bound, src_upper, src_lower)
    drag = PointDrawTool(renderers=[pts_renderer], add=False)
    p.add_tools(drag)
    p.toolbar.active_drag = drag

    bars = figure(title="Accuracy", width=360, height=260, x_range=["train", "test"],
                  y_range=(0, 1.05))
    bars.vbar(x="split", top="accuracy", width=0.5, source=src_bars, color=COLORS["data"])
    bars.yaxis.axis_label = "accuracy"

    state = {"split": None, "model": None, "drawing": False}

    def settings_now():
        return {"dataset": dataset.value, "noise_sd": noise.value,
                "test_fraction": test_frac.value}

    def c_value():
        return 10.0 ** c.value

    def gamma_value():
        return 10.0 ** gamma.value

    def update_labels():
        c.title = f"C = {c_value():.2f} (log10 C = {c.value:g})"
        gamma.title = f"gamma = {gamma_value():.2f} (RBF only)"

    def draw(model):
        split = state["split"]
        x, y = split["x"], split["label"]
        role = np.array(["train"] * len(y), dtype=object)
        role[split["test"]] = "test"
        sv = np.zeros(len(y), dtype=bool)
        sv[model["support_indices"]] = True
        state["drawing"] = True
        try:
            src_pts.data = dict(x1=x[:, 0], x2=x[:, 1],
                                label=np.where(y > 0, "+1", "-1").tolist(),
                                role=role.astype(str), sv=sv)
        finally:
            state["drawing"] = False
        sv_view.filter = BooleanFilter(booleans=[bool(v) for v in sv])
        grid = engine.decision_grid(model)
        gx, gy = np.meshgrid(grid["x1"], grid["x2"])
        src_bound.data = _contour_data(gx, gy, grid["f"], 0.0)
        src_upper.data = _contour_data(gx, gy, grid["f"], 1.0)
        src_lower.data = _contour_data(gx, gy, grid["f"], -1.0)
        src_bars.data = dict(split=["train", "test"],
                             accuracy=[model["train_accuracy"], model["test_accuracy"]])
        facts.source.data = _facts_data(model)

    def fit_current(report=None):
        update_labels()
        try:
            model = engine.fit(state["split"], kernel.value, c_value(), gamma_value())
        except ValueError as exc:
            status.text = error(str(exc))
            return None
        state["model"] = model
        draw(model)
        text = (f"support vectors: {model['support_count']}; "
                f"train accuracy {model['train_accuracy']:.3f}, "
                f"test accuracy {model['test_accuracy']:.3f}")
        if report:
            text = report + "; " + text
        status.text = ok(text)
        return model

    def regenerate():
        try:
            state["split"] = edit.reset_split(settings_now(), seed=0)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        fit_current()

    def refresh():
        regenerate()

    def on_settings_change(attr, old, new):
        regenerate()

    def on_drag(attr, old, new):
        """Refit after a drag: move the dragged points, keep their roles."""
        if state["drawing"] or state["split"] is None or state["model"] is None:
            return
        before = state["model"]
        xs, ys = new.get("x1", []), new.get("x2", [])
        split = state["split"]
        moved = None
        for i, (xv, yv) in enumerate(zip(xs, ys)):
            if i >= len(split["label"]):
                break
            if abs(split["x"][i, 0] - xv) > 1e-12 or abs(split["x"][i, 1] - yv) > 1e-12:
                try:
                    split = edit.move_point(split, i, xv, yv)
                except ValueError as exc:
                    status.text = error(str(exc))
                    return
                moved = i
        state["split"] = split
        model = fit_current()
        if model is not None and moved is not None:
            rep = edit.report_change(before, model, moved)
            status.text = ok(_edit_text(rep))

    def on_tap(event):
        """Add mode: a click adds a point of the chosen label, then refits."""
        if not add_mode.active or state["split"] is None:
            return
        label = 1 if add_label.value == "+1" else -1
        try:
            check_capacity(len(state["split"]["label"]))
            before = state["model"]
            state["split"] = edit.add_point(state["split"], event.x, event.y, label)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        model = fit_current()
        if model is not None and before is not None:
            rep = edit.report_change(before, model, len(state["split"]["label"]) - 1)
            status.text = ok("point added (label " + add_label.value + "); " + _edit_text(rep))

    def on_reset():
        regenerate()
        status.text = ok("Reset to generated data; " + _plain(status.text))

    dataset.on_change("value", on_settings_change)
    kernel.on_change("value", lambda attr, old, new: fit_current())
    c.on_change("value", lambda attr, old, new: fit_current())
    gamma.on_change("value", lambda attr, old, new: fit_current())
    noise.on_change("value", on_settings_change)
    test_frac.on_change("value", on_settings_change)
    src_pts.on_change("data", on_drag)
    p.on_event("tap", on_tap)
    reset_btn.on_click(on_reset)

    regenerate()
    panel = control_panel(
        ("Data", [dataset, noise, test_frac]),
        ("Model", [kernel, c, gamma]),
        ("Edit", [add_mode, add_label, reset_btn]),
        ("Run", [status]),
    )
    layout = tab_layout(panel, [p, bars], facts,
                        intro="Start here. The dots are your data; the solid line is the boundary; "
                              "the dashed lines are the margin edges. Ringed dots are the support "
                              "vectors. Drag a dot or turn on Add mode to change the data.")
    actions = {"train": fit_current, "refresh": refresh, "reset": on_reset}
    return layout, actions


def _edit_text(rep):
    """One line for the edit status: what changed and whether the moved point entered the margin."""
    return (f"w changed: {rep['w_changed']}; b changed: {rep['b_changed']}; "
            f"support set changed: {rep['support_set_changed']}; "
            f"entered margin: {rep['entered_margin']}")


def draw_contours(p, src_bound, src_upper, src_lower):
    """Draw boundary and margin edges; each source holds one segment per row (multi_line)."""
    p.multi_line("x", "y", source=src_bound, line_color="#c2185b", line_width=4,
                 legend_label="boundary f=0")
    p.multi_line("x", "y", source=src_upper, line_color="#00a37a", line_width=2,
                 line_dash="dashed", legend_label="margin f=+1")
    p.multi_line("x", "y", source=src_lower, line_color="#4a148c", line_width=2,
                 line_dash="dashed", legend_label="margin f=-1")


def _plain(html):
    """Strip the minimal markup of status text so it can be prefixed again."""
    return str(html).replace("<", "").replace(">", "")


def _contour_data(gx, gy, f, level):
    """Return x/y segment coordinates of the level set f = level on the grid.

    Pure numpy: for each grid cell edge where f - level changes sign, the crossing
    is found by linear interpolation; crossings are joined into one segment per cell.
    """
    g = f - level
    xs, ys = [], []
    rows, cols = g.shape
    for i in range(rows - 1):
        for j in range(cols - 1):
            corners = [g[i, j], g[i, j + 1], g[i + 1, j + 1], g[i + 1, j]]
            if min(corners) > 0 or max(corners) < 0:
                continue
            pts = []
            edges = [((i, j), (i, j + 1)), ((i, j + 1), (i + 1, j + 1)),
                     ((i + 1, j + 1), (i + 1, j)), ((i + 1, j), (i, j))]
            for (a, b) in edges:
                fa, fb = g[a], g[b]
                if (fa > 0) != (fb > 0):
                    t = fa / (fa - fb)
                    px = gx[a] + t * (gx[b] - gx[a])
                    py = gy[a] + t * (gy[b] - gy[a])
                    pts.append((px, py))
            if len(pts) == 2:
                xs.append([pts[0][0], pts[1][0]])
                ys.append([pts[0][1], pts[1][1]])
    return dict(x=xs, y=ys)


def _facts_data(model):
    return {"item": ["train accuracy", "test accuracy", "support vectors"],
            "value": [model["train_accuracy"], model["test_accuracy"], model["support_count"]]}
