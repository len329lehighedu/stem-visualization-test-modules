"""Probability tab: from weighted inputs to a score and a probability."""
import numpy as np
from bokeh.models import ColumnDataSource, Select, Slider, Button, RadioButtonGroup, Div
from bokeh.plotting import figure
from bokeh.layouts import column

from module_theme import (control_panel, tab_layout, draw_points, draw_model,
                          status_div, ok, error, COLORS)

TAB = {"id": "probability", "title": "Probability", "order": 1}

INPUTS = [("income", "b1"), ("debt ratio", "b2"), ("years employed", "b3")]


def probability_tab_layout(engine, storage):
    """Build the probability tab; return (layout, actions)."""
    fitted = engine.fitted
    applicant_pick = Select(title="Applicant to follow",
                            options=[str(i) for i in range(1, 21)], value="1")
    coef_income = Slider(title="Income weight (per SD)", start=-3, end=3, value=fitted["b1"], step=0.05)
    coef_debt = Slider(title="Debt ratio weight (per SD)", start=-3, end=3, value=fitted["b2"], step=0.05)
    coef_years = Slider(title="Years employed weight (per SD)", start=-3, end=3, value=fitted["b3"], step=0.05)
    intercept = Slider(title="Intercept", start=-6, end=2, value=fitted["b0"], step=0.05)
    input_pick = RadioButtonGroup(labels=[name for name, _ in INPUTS], active=0)
    reset_btn = Button(label="Reset to fitted weights", button_type="warning")
    status = status_div()
    formula = Div(text="", sizing_mode="stretch_width")

    bars_src = ColumnDataSource(dict(term=[], value=[]))
    curve_src = ColumnDataSource(dict(s=[], p=[]))
    here_src = ColumnDataSource(dict(s=[], p=[]))
    dots_src = ColumnDataSource(dict(s=[], p=[]))
    input_curve_src = ColumnDataSource(dict(z=[], p=[]))
    input_here_src = ColumnDataSource(dict(z=[], p=[]))

    bars = figure(title="Contribution to score (selected applicant)", height=260,
                  x_axis_label="contribution to score", y_range=[], tools="")
    bars.hbar(y="term", right="value", height=0.6, source=bars_src, color=COLORS["truth"])

    curve = figure(title="Logistic curve: score to probability", height=320,
                   x_axis_label="score s", y_axis_label="probability p", y_range=(0, 1))
    draw_model(curve, curve_src, "s", "p", "Logistic curve")
    draw_points(curve, dots_src, "s", "p", "Built-in applicants")
    curve.scatter("s", "p", source=here_src, size=14, color=COLORS["highlight"],
                  legend_label="This applicant")

    input_curve = figure(title="Probability against one input (others at their average)", height=320,
                         x_axis_label="input (z-score)", y_axis_label="probability p", y_range=(0, 1))
    draw_model(input_curve, input_curve_src, "z", "p", "Probability curve")
    input_curve.scatter("z", "p", source=input_here_src, size=14, color=COLORS["highlight"],
                        legend_label="This applicant")

    def current():
        return engine.current_weights(storage)

    def selected_index():
        return int(applicant_pick.value) - 1

    def selected_input():
        return INPUTS[input_pick.active]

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
        s_all, p_all = engine.probabilities(w)
        grid = np.linspace(-8, 8, 200)
        curve_src.data = dict(s=grid, p=1.0 / (1.0 + np.exp(-grid)))
        dots_src.data = dict(s=s_all[::10], p=p_all[::10])
        i = selected_index()
        info = engine.score_applicant(engine.z[i], w)
        here_src.data = dict(s=[info["score"]], p=[info["probability"]])
        terms = info["contributions"]
        names = list(terms.keys())
        bars.y_range.factors = names[::-1]
        bars_src.data = dict(term=names, value=[terms[k] for k in names])
        _, key = selected_input()
        zgrid = np.linspace(-3, 3, 200)
        others = dict(w)
        others[key] = 0.0
        base = engine.score_applicant(np.zeros(3), others)["score"]
        slope = w[key]
        score_on_grid = base + slope * zgrid
        input_curve_src.data = dict(z=zgrid, p=1.0 / (1.0 + np.exp(-score_on_grid)))
        z_here = float(engine.z[i][[k for _, k in INPUTS].index(key)])
        s_here = base + slope * z_here
        input_here_src.data = dict(z=[z_here], p=[1.0 / (1.0 + np.exp(-s_here))])
        z = engine.z[i]
        formula.text = (
            f"<p>Applicant {i + 1}, live numbers:</p>"
            f"$$s = {w['b0']:.3f} + ({w['b1']:.3f})({z[0]:.3f}) + ({w['b2']:.3f})({z[1]:.3f}) + ({w['b3']:.3f})({z[2]:.3f}) = {info['score']:.3f}$$"
            f"$$p = \\frac{{1}}{{1+e^{{-({info['score']:.3f})}}}} = {info['probability']:.3f}$$"
        )
        status.text = ok(f"Applicant {i + 1}: probability {info['probability']:.3f}")

    def set_from_sliders():
        if quiet:  # the slider moved only because the shared weights changed
            return
        engine.set_weights(storage, dict(b0=intercept.value, b1=coef_income.value,
                                         b2=coef_debt.value, b3=coef_years.value))
        refresh()

    def follow_shared(weights=None):
        """Show the shared weights on this tab, whichever tab changed them."""
        if sync_sliders():
            refresh()

    def reset():
        engine.reset_weights(storage)
        follow_shared()
        status.text = ok("Restored the fitted weights.")

    for w in (coef_income, coef_debt, coef_years, intercept):
        w.on_change("value", lambda attr, old, new: set_from_sliders())
    applicant_pick.on_change("value", lambda attr, old, new: refresh())
    input_pick.on_change("active", lambda attr, old, new: refresh())
    reset_btn.on_click(reset)
    engine.subscribe(follow_shared)
    sync_sliders()
    refresh()

    panel = control_panel(
        ("Applicant", [applicant_pick]),
        ("Model", [coef_income, coef_debt, coef_years, intercept, reset_btn, status]),
        ("Curve input", [input_pick]),
    )
    layout = tab_layout(panel, column(formula, bars, curve, input_curve, sizing_mode="stretch_width"),
                        intro="See how weighted applicant inputs add up to a score and how the S-shaped curve turns the score into a probability.")
    return layout, {"train": set_from_sliders, "refresh": refresh, "reset": reset, "sync": follow_shared}
