"""Overfitting tab: training and validation MAE against depth, computed on request.

Opening the tab draws only a light placeholder; the sweep runs when the student
presses Compute sweep. Moving the trees slider marks the curves as stale instead of
refitting, and switching the split only draws sweeps already computed. Depth moves
never refit.
"""
import numpy as np
from bokeh.layouts import column
from bokeh.models import (Band, Button, ColumnDataSource, Select, Slider, Span)
from bokeh.plotting import figure

from engine.overfit import DEPTHS, cached_sweep, depth_sweep, scatter_at_depth
from module_theme import (COLORS, control_panel, draw_model, draw_points,
                          error, ok, status_div, tab_layout)

TAB = {"title": "Overfitting", "order": 6}
SEED = 0
DEPTH_UNLIMITED_POS = len(DEPTHS)  # slider position 21 means unlimited (None)
SPLITS = ("random", "catalyst_grouped")
SPLIT_LABEL = {"random": "random split", "catalyst_grouped": "catalyst-grouped split"}


def _depth_of(position):
    """Slider position 1..21 to a max_depth, where 21 is unlimited (None)."""
    pos = int(position)
    return None if pos >= DEPTH_UNLIMITED_POS else pos


def _x_of(depth):
    """Plot x coordinate: depth index, unlimited drawn last."""
    return DEPTH_UNLIMITED_POS if depth is None else depth


def _depth_text(depth):
    return "unlimited" if depth is None else str(depth)


def overfitting_tab_layout(engine, storage):
    """Build the Overfitting tab. Returns (layout, actions)."""
    df, _ = engine.data()
    trees = Slider(title="Number of trees (5 to 300)", start=5, end=300, value=100,
                   step=5, name="n_trees")
    depth = Slider(title="Tree depth (1 to 20, unlimited)", start=1,
                   end=DEPTH_UNLIMITED_POS, value=8, step=1, name="max_depth")
    split_view = Select(title="Split shown (both, random, catalyst-grouped)",
                        value="both",
                        options=[("both", "both"), ("random", "random"),
                                 ("catalyst_grouped", "catalyst-grouped")],
                        name="split_view")
    compute_btn = Button(label="Compute sweep", button_type="primary", name="compute")
    status = status_div()

    curve_fig = figure(title="Training and validation MAE against depth",
                       sizing_mode="stretch_width", height=420,
                       x_axis_label="tree depth (unlimited drawn last)",
                       y_axis_label="MAE (C2 yield units)")
    empty = {"x": [], "y": []}
    series = {}
    for key, label, color in (("train_random", "training MAE, random split", COLORS["train"]),
                              ("val_random", "validation MAE, random split", COLORS["validation"]),
                              ("train_catalyst_grouped", "training MAE, catalyst-grouped split", COLORS["train"]),
                              ("val_catalyst_grouped", "validation MAE, catalyst-grouped split", COLORS["validation"])):
        src = ColumnDataSource(dict(empty))
        series[key] = src
        dash = "dashed" if key.startswith("train") else "solid"
        curve_fig.line("x", "y", source=src, line_color=color, line_width=2.2,
                       line_dash=dash, legend_label=label)
        curve_fig.scatter("x", "y", source=src, color=color, size=9)
    gap_src = ColumnDataSource({"x": [], "lower": [], "upper": []})
    curve_fig.add_layout(Band(base="x", lower="lower", upper="upper",
                              source=gap_src, fill_color=COLORS["muted"],
                              fill_alpha=0.15))
    best_span = Span(location=None, dimension="height", line_color=COLORS["truth"],
                     line_dash="dotted", line_width=1.5)
    curve_fig.add_layout(best_span)
    point_src = ColumnDataSource({"x": [], "y": [], "label": []})
    curve_fig.scatter("x", "y", source=point_src, color=COLORS["truth"], size=14,
                      marker="diamond", legend_label="chosen depth")
    curve_fig.xaxis.ticker = list(range(1, DEPTH_UNLIMITED_POS + 1))
    curve_fig.xaxis.major_label_overrides = {DEPTH_UNLIMITED_POS: "unlimited"}

    scatter_fig = figure(title="Predicted against measured at the chosen depth",
                         sizing_mode="stretch_width", height=380,
                         x_axis_label="measured C2y (% yield)",
                         y_axis_label="predicted C2y (% yield)")
    scatter_src = {"training": ColumnDataSource(dict(empty)),
                   "validation": ColumnDataSource(dict(empty))}
    draw_points(scatter_fig, scatter_src["training"], "x", "y", "train",
                label="training points")
    draw_points(scatter_fig, scatter_src["validation"], "x", "y", "validation",
                label="validation points")
    diag_src = ColumnDataSource({"x": [], "y": []})
    draw_model(scatter_fig, diag_src, "x", "y", "y = x", line_dash="dashed")

    # Trees value the stored curves were computed with; None until the first Compute.
    shown = {"trees": None, "stale": False}

    def compute(split_name):
        """Return the sweep for one split, fitting it only when it is not cached."""
        n_trees = int(shown["trees"] or trees.value)
        key = (split_name, n_trees, SEED, "default inputs")
        inputs = engine.default_inputs()
        frame = df.copy()
        frame.attrs["inputs"] = inputs
        return cached_sweep(storage, key, lambda: depth_sweep(frame, n_trees,
                                                              split_name, SEED))

    def cached(split_name):
        """Return the stored sweep for one split, or None; never fits."""
        n_trees = int(shown["trees"] or trees.value)
        return storage.get("overfit_sweeps", {}).get((split_name, n_trees, SEED, "default inputs"))

    def selected_splits():
        return list(SPLITS) if split_view.value == "both" else [split_view.value]

    def clear_plots():
        for src in series.values():
            src.data = dict(empty)
        gap_src.data = {"x": [], "lower": [], "upper": []}
        best_span.location = None
        point_src.data = {"x": [], "y": [], "label": []}
        for src in scatter_src.values():
            src.data = dict(empty)
        diag_src.data = {"x": [], "y": []}

    def draw_curves(sweeps):
        """Draw the given sweeps (split name to sweep); splits missing from it are blanked."""
        primary = next(iter(sweeps.values()))
        x = np.array([_x_of(d) for d in primary["depths"]], float)
        for s in SPLITS:
            sweep = sweeps.get(s)
            series[f"train_{s}"].data = ({"x": x, "y": sweep["train_mae"]} if sweep else dict(empty))
            series[f"val_{s}"].data = ({"x": x, "y": sweep["val_mae"]} if sweep else dict(empty))
        best_span.location = _x_of(primary["best_depth"])
        val = primary["val_mae"]
        train = primary["train_mae"]
        start = primary["gap_start"]
        start_index = len(x) if start is None else list(primary["depths"]).index(start)
        gap_src.data = {"x": x[start_index:], "lower": train[start_index:],
                        "upper": val[start_index:]}
        return primary

    def draw_point(primary):
        chosen = _depth_of(depth.value)
        idx = list(primary["depths"]).index(chosen)
        x = _x_of(chosen)
        point_src.data = {"x": [x, x],
                          "y": [primary["train_mae"][idx], primary["val_mae"][idx]],
                          "label": ["training", "validation"]}
        s = scatter_at_depth(primary, chosen)
        scatter_src["training"].data = {"x": s["training"]["measured"],
                                        "y": s["training"]["predicted"]}
        scatter_src["validation"].data = {"x": s["validation"]["measured"],
                                          "y": s["validation"]["predicted"]}
        lo = float(min(np.min(s["training"]["measured"]), np.min(s["validation"]["measured"])))
        hi = float(max(np.max(s["training"]["measured"]), np.max(s["validation"]["measured"])))
        diag_src.data = {"x": [lo, hi], "y": [lo, hi]}
        scatter_fig.title.text = f"Predicted against measured at depth {_depth_text(chosen)}"

    def describe_status(prefix):
        names = " and ".join(SPLIT_LABEL[s] for s in selected_splits())
        stale = " (from older settings: press Compute sweep to update)" if shown["stale"] else ""
        return (f"{prefix} Sweep: {int(shown['trees'] or trees.value)} trees, {names}; "
                f"depth {_depth_text(_depth_of(depth.value))} shown.{stale}")

    def show_cached():
        """Draw the selected splits from the stored sweeps. Returns False when one is missing."""
        sweeps = {s: cached(s) for s in selected_splits()}
        if any(v is None for v in sweeps.values()):
            return False
        primary = draw_curves(sweeps)
        draw_point(primary)
        return True

    def compute_sweep():
        """Fit only the missing (split, trees) sweeps, then draw everything."""
        shown["trees"] = int(trees.value)
        shown["stale"] = False
        try:
            sweeps = {s: compute(s) for s in selected_splits()}
            primary = draw_curves(sweeps)
            draw_point(primary)
        except ValueError as err:
            status.text = error(str(err))
            return
        best = _depth_text(primary["best_depth"])
        gap = primary["gap_start"]
        gap_text = "not reached" if gap is None else _depth_text(gap)
        status.text = ok(describe_status(
            f"Sweep done. Best depth (lowest validation MAE): {best}; gap starts at: {gap_text}."))

    def refresh():
        """Called when the tab opens: draw cached results if any, never compute."""
        if shown["trees"] is None:
            clear_plots()
            status.text = ok("Press Compute sweep to fit the forests (takes a little while).")
            return
        try:
            if not show_cached():
                shown["stale"] = True
                status.text = ok(describe_status("Not computed yet for this split; press Compute sweep."))
        except ValueError as err:
            status.text = error(str(err))

    def on_trees(attr, old, new):
        # Moving trees never fits: mark the shown curves as stale until Compute is pressed.
        if shown["trees"] is not None and int(new) != shown["trees"]:
            shown["stale"] = True
            status.text = ok(describe_status("Trees changed; press Compute sweep to update."))

    def on_depth(attr, old, new):
        if shown["trees"] is None:
            return
        try:
            primary = next(iter(sweeps for sweeps in [{s: cached(s) for s in selected_splits()}]
                               if all(v is not None for v in sweeps.values()))
                           .values()) if False else None
            sweeps = {s: cached(s) for s in selected_splits()}
            if any(v is None for v in sweeps.values()):
                status.text = ok(describe_status("Depth moved; press Compute sweep for this split."))
                return
            draw_point(next(iter(sweeps.values())))
        except ValueError as err:
            status.text = error(str(err))
            return
        status.text = ok(describe_status("Depth moved; no refit."))

    def on_split(attr, old, new):
        # Switching the split never fits: draw cached sweeps, or wait for Compute sweep.
        if shown["trees"] is None:
            return
        try:
            if show_cached():
                shown["stale"] = False
                status.text = ok(describe_status("Split changed; drawn from stored sweeps."))
            else:
                shown["stale"] = True
                status.text = ok(describe_status("Split changed; not computed yet, press Compute sweep."))
        except ValueError as err:
            status.text = error(str(err))

    compute_btn.on_click(compute_sweep)
    trees.on_change("value", on_trees)
    depth.on_change("value", on_depth)
    split_view.on_change("value", on_split)
    panel = control_panel(("Model", [trees, depth]), ("Split", [split_view]),
                          ("Run", [compute_btn, status]))
    intro_text = ("Press Compute sweep, then move the depth. The solid curve is error on "
                  "validation experiments the forest did not fit; the dashed curve is error "
                  "on training experiments. Look for where the two curves split apart: "
                  "that is where the forest starts to memorise.")
    main = column(curve_fig, scatter_fig, sizing_mode="stretch_width")
    layout = tab_layout(panel, main, intro=intro_text)
    clear_plots()
    refresh()
    return layout, {"compute": compute_sweep, "refresh": refresh, "trees": on_trees,
                    "depth": on_depth, "split": on_split}
