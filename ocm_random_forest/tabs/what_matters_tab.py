"""What matters tab: validation permutation importance and partial dependence.

The tab only reads the forest the Train tab stored under storage["run"]; it never trains one.
"""
import numpy as np
from bokeh.layouts import column
from bokeh.models import Button, ColumnDataSource, Select, Slider, Toggle
from bokeh.plotting import figure

from module_theme import (COLORS, control_panel, draw_model, error, ok,
                          status_div, tab_layout)
from engine.explain import (correlated_pairs, density_gaps, importance_rank,
                            partial_dependence, validation_importance)
from engine.labels import readable_label

TAB = {"title": "What matters", "order": 6}
INTRO = ("Rank the inputs by how much validation error grows when each is scrambled, "
         "then pick one input to see how the predicted C2 yield changes with it. "
         "Importance measures reliance by the model, not cause. Curves are unreliable "
         "where the grey marks show no data. Correlated inputs share their importance: "
         "the model can rely on either one, so scrambling a single member of a pair "
         "understates it.")
GREY = "#8a94a0"
NO_FOREST = "Train a forest first in the Train tab."


def _correlation_text(pairs):
    """Plain-language note listing correlated input pairs, or an empty string."""
    if not pairs:
        return " No strongly correlated inputs were found."
    named = "; ".join(f"{readable_label(a)} and {readable_label(b)} (r = {r:.2f})"
                      for a, b, r in pairs)
    return (f" Strongly correlated inputs: {named}. Their importance is shared "
            "between them, so read each of them with care.")


def what_matters_tab_layout(engine, storage):
    """Build the importance bars and partial dependence curve. Returns (layout, actions)."""
    status = status_div()
    repeats = Slider(title="Shuffles per input (repeats)", start=3, end=30, value=10, step=1)
    select = Select(title="Input for the curve (or click a bar)", value="", options=[])
    show_ind = Toggle(label="Individual curves: off", active=False, button_type="default")
    run_btn = Button(label="Compute importance", button_type="primary")
    bar_src = ColumnDataSource({"input": [], "label": [], "mean": [], "lower": [], "upper": []})
    bar_fig = figure(title="Permutation importance on validation data",
                     sizing_mode="stretch_width", height=560, y_range=[],
                     x_axis_label="rise in validation MAE (% points)", tools="tap")
    bar_fig.hbar(y="label", right="mean", height=0.6, source=bar_src, color=COLORS["data"])
    bar_fig.segment(x0="lower", y0="label", x1="upper", y1="label", source=bar_src,
                    line_color="#2c3e50", line_width=2)
    pd_src = {"avg": ColumnDataSource({"x": [], "y": []}),
              "ind": ColumnDataSource({"x": [], "ys": []}),
              "train": ColumnDataSource({"x": [], "y": []}),
              "val": ColumnDataSource({"x": [], "y": []})}
    pd_fig = figure(title="Partial dependence", sizing_mode="stretch_width", height=380,
                    x_axis_label="input", y_axis_label="predicted C2y (% yield)")
    pd_fig.multi_line(xs="x", ys="ys", source=pd_src["ind"], line_color=COLORS["muted"],
                      line_alpha=0.25, line_width=1)
    draw_model(pd_fig, pd_src["avg"], "x", "y", "average curve")
    pd_fig.scatter(x="x", y="y", source=pd_src["train"], color=GREY,
                   marker="dash", size=12, legend_label="training experiments")
    pd_fig.scatter(x="x", y="y", source=pd_src["val"], color=GREY,
                   marker="triangle", size=8, legend_label="validation experiments")
    state = {"order": []}

    def clear_bars():
        bar_src.data = {"input": [], "label": [], "mean": [], "lower": [], "upper": []}
        bar_fig.y_range.factors = []
        state["order"] = []
        select.options = []
        select.value = ""

    def clear_curve():
        pd_src["avg"].data = {"x": [], "y": []}
        pd_src["ind"].data = {"x": [], "ys": []}
        pd_src["train"].data = {"x": [], "y": []}
        pd_src["val"].data = {"x": [], "y": []}

    def compute_importance():
        run = storage.get("run")
        if run is None:
            # No training here: the forest must come from the Train tab (acceptance AC8).
            clear_bars()
            clear_curve()
            status.text = error(NO_FOREST)
            return
        res = validation_importance(run, int(repeats.value), run["seed"])
        if "message" in res:
            clear_bars()
            clear_curve()
            status.text = error(res["message"])
            return
        rows = res["importances"]
        order = importance_rank(rows)
        names = [readable_label(n) for n in order]
        means = [rows[n]["mean"] for n in order]
        stds = [rows[n]["std"] for n in order]
        bar_src.data = {"input": order, "label": names, "mean": means,
                        "lower": [m - s for m, s in zip(means, stds)],
                        "upper": [m + s for m, s in zip(means, stds)]}
        # Largest bar at the top: the factor list runs bottom to top.
        bar_fig.y_range.factors = list(reversed(names))
        state["order"] = order
        select.options = [(n, readable_label(n)) for n in order]
        select.value = order[0] if order else ""
        skipped = ("; skipped (no variation): " + ", ".join(res["skipped"])) if res["skipped"] else ""
        pairs = correlated_pairs(run)
        pair_text = _correlation_text(pairs) if isinstance(pairs, list) else ""
        status.text = ok(f"Importance from {repeats.value} shuffles per input on "
                         f"{len(run['split']['validation'])} validation rows, most to least "
                         f"important{skipped}." + pair_text)
        draw_curve()

    def draw_curve():
        run = storage.get("run")
        if run is None or not state["order"]:
            return
        feature = select.value if select.value in state["order"] else state["order"][0]
        res = partial_dependence(run, feature, seed=run["seed"])
        if "message" in res:
            clear_curve()
            status.text = error(res["message"])
            return
        label = readable_label(feature)
        pd_fig.title.text = f"Partial dependence on {label}"
        pd_fig.xaxis.axis_label = label
        pd_src["avg"].data = {"x": res["grid"], "y": res["average"]}
        if show_ind.active:
            pd_src["ind"].data = {"x": [res["grid"]] * len(res["individual"]),
                                  "ys": [row for row in res["individual"]]}
        else:
            pd_src["ind"].data = {"x": [], "ys": []}
        lo_y, span_y = float(np.min(res["average"])), float(np.ptp(res["average"])) or 1.0
        rug_y = lo_y - 0.04 * span_y
        pd_src["train"].data = {"x": res["train_values"],
                                "y": np.full(len(res["train_values"]), rug_y)}
        pd_src["val"].data = {"x": res["validation_values"],
                              "y": np.full(len(res["validation_values"]), rug_y)}
        gaps = density_gaps(res["train_values"], res["validation_values"], res["grid"])
        text = (f" Gap with no real experiment near {gaps[0][0]:.3g} to {gaps[0][1]:.3g}: "
                "do not trust the curve there.") if gaps else ""
        status.text = ok(f"Curve for {label}." + text)

    def on_select(attr, old, new):
        draw_curve()

    def on_bar_tap(attr, old, new):
        if not new:
            return
        names = bar_src.data.get("input", [])
        if new[0] < len(names):
            select.value = names[new[0]]

    def on_toggle(attr, old, new):
        show_ind.label = "Individual curves: on" if new else "Individual curves: off"
        draw_curve()

    def refresh():
        """Runs when the tab opens: draws the newest stored forest, or says none exists."""
        compute_importance()

    run_btn.on_click(compute_importance)
    select.on_change("value", on_select)
    show_ind.on_change("active", on_toggle)
    bar_src.selected.on_change("indices", on_bar_tap)
    panel = control_panel(("Importance", [repeats, run_btn]),
                          ("Curve", [select, show_ind]),
                          ("Status", [status]))
    main = column(bar_fig, pd_fig, sizing_mode="stretch_width")
    layout = tab_layout(panel, main, intro=INTRO)
    refresh()
    return layout, {"compute": compute_importance, "refresh": refresh, "draw_curve": draw_curve}
