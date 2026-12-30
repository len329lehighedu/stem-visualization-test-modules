"""Threshold tab: who is approved and refused, and the two kinds of error."""
import numpy as np
from bokeh.models import ColumnDataSource, Slider
from bokeh.plotting import figure
from bokeh.layouts import column

from module_theme import (control_panel, tab_layout, draw_points, facts_table, facts, status_div, ok, COLORS)

TAB = {"id": "threshold", "title": "Threshold", "order": 2}

MISSED = "#0e7490"
WRONG = "#e8720c"


def threshold_tab_layout(engine, storage):
    """Build the threshold tab; return (layout, actions)."""
    fitted = engine.fitted
    threshold = Slider(title="Decision threshold (refuse if p at or above this)",
                       start=0.01, end=0.99, value=0.5, step=0.01)
    coef_income = Slider(title="Income weight (per SD)", start=-3, end=3, value=fitted["b1"], step=0.05)
    coef_debt = Slider(title="Debt ratio weight (per SD)", start=-3, end=3, value=fitted["b2"], step=0.05)
    coef_years = Slider(title="Years employed weight (per SD)", start=-3, end=3, value=fitted["b3"], step=0.05)
    intercept = Slider(title="Intercept", start=-6, end=2, value=fitted["b0"], step=0.05)
    status = status_div()

    approved_src = ColumnDataSource(dict(x=[], y=[]))
    defaulted_ok_src = ColumnDataSource(dict(x=[], y=[]))
    missed_src = ColumnDataSource(dict(x=[], y=[]))
    wrong_src = ColumnDataSource(dict(x=[], y=[]))
    refused_def_src = ColumnDataSource(dict(x=[], y=[]))
    sweep_src = ColumnDataSource(dict(t=[], missed=[], wrong=[]))
    marker_src = ColumnDataSource(dict(t=[], missed=[], wrong=[]))

    scatter = figure(title="Applicants at this threshold", height=380,
                     x_axis_label="income (z-score)", y_axis_label="debt ratio (z-score)")
    draw_points(scatter, approved_src, "x", "y", "data", label="Repaid, approved",
                size=8, color=COLORS["repaid"], alpha=0.5)
    draw_points(scatter, defaulted_ok_src, "x", "y", "data", label="Defaulted, refused",
                size=8, color=COLORS["defaulted"], alpha=0.5)
    draw_points(scatter, missed_src, "x", "y", "data", label="Missed defaulter",
                size=12, marker="circle_x", color=MISSED, line_width=2)
    draw_points(scatter, wrong_src, "x", "y", "data", label="Wrongly refused",
                size=12, marker="square", color=WRONG)

    sweep = figure(title="Errors across thresholds", height=300,
                   x_axis_label="decision threshold", y_axis_label="count of applicants")
    sweep.line("t", "missed", source=sweep_src, color=MISSED, line_width=3.2, legend_label="Missed defaulters")
    sweep.line("t", "wrong", source=sweep_src, color=WRONG, line_width=3.2, legend_label="Wrongly refused")
    sweep.scatter("t", "missed", source=marker_src, size=10, color=MISSED)
    sweep.scatter("t", "wrong", source=marker_src, size=10, color=WRONG)

    counts = facts_table({"approved": 0})

    def current():
        return engine.current_weights(storage)

    quiet = False  # True while the sliders take the shared values: those moves are not user input

    def sync_sliders():
        """Move the sliders to the shared weights; True when one of them moved."""
        nonlocal quiet
        w = current()
        changed = False
        quiet = True
        try:
            for slider, key in ((coef_income, "b1"), (coef_debt, "b2"),
                                (coef_years, "b3"), (intercept, "b0")):
                if slider.value != w[key]:
                    slider.value = w[key]
                    changed = True
        finally:
            quiet = False
        return changed

    def refresh():
        w = current()
        t = float(threshold.value)
        refused = engine.decisions(w, t)
        d = engine.defaulted
        z = engine.z
        approved_src.data = dict(x=z[~refused & ~d, 0], y=z[~refused & ~d, 1])
        refused_def_src.data = dict(x=z[refused & d, 0], y=z[refused & d, 1])
        defaulted_ok_src.data = dict(x=z[refused & d, 0], y=z[refused & d, 1])
        missed_src.data = dict(x=z[~refused & d, 0], y=z[~refused & d, 1])
        wrong_src.data = dict(x=z[refused & ~d, 0], y=z[refused & ~d, 1])
        grid, missed, wrong = engine.threshold_sweep(w)
        sweep_src.data = dict(t=grid, missed=missed, wrong=wrong)
        idx = int(round(t * 100)) - 1
        marker_src.data = dict(t=[t], missed=[missed[idx]], wrong=[wrong[idx]])
        c = engine.confusion(w, t)
        counts.source.data = facts({
            "approved": c["approved"], "refused": c["refused"],
            "missed defaulters": c["FN"], "wrongly refused": c["FP"],
            "precision": "undefined" if c["precision"] is None else c["precision"],
            "recall": "undefined" if c["recall"] is None else c["recall"],
        })
        status.text = ok(f"Approved {c['approved']}, refused {c['refused']} (total {c['n']}).")

    def set_weights_and_refresh():
        if quiet:  # the slider moved only because the shared weights changed
            return
        engine.set_weights(storage, dict(b0=intercept.value, b1=coef_income.value,
                                         b2=coef_debt.value, b3=coef_years.value))
        refresh()

    def follow_shared(weights=None):
        """Show the shared weights on this tab, whichever tab changed them."""
        if sync_sliders():
            refresh()

    threshold.on_change("value", lambda attr, old, new: refresh())
    for w in (coef_income, coef_debt, coef_years, intercept):
        w.on_change("value", lambda attr, old, new: set_weights_and_refresh())
    engine.subscribe(follow_shared)
    sync_sliders()
    refresh()

    panel = control_panel(
        ("Decision", [threshold]),
        ("Model", [coef_income, coef_debt, coef_years, intercept, status]),
    )
    layout = tab_layout(panel, column(scatter, sweep, sizing_mode="stretch_width"), counts,
                        intro="Drag the decision threshold and watch who is approved and who is refused.")
    return layout, {"train": refresh, "refresh": refresh, "sync": follow_shared}
