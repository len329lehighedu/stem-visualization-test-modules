"""Applicant tab: score one typed applicant."""
import numpy as np
from bokeh.models import ColumnDataSource, TextInput, Slider, Button
from bokeh.plotting import figure
from bokeh.layouts import column

from module_theme import (control_panel, tab_layout, facts_table, facts, status_div, ok, error,
                          COLORS)

TAB = {"id": "applicant", "title": "Applicant", "order": 5}


def applicant_tab_layout(engine, storage):
    """Build the applicant tab; return (layout, actions)."""
    income = TextInput(title="Income (thousand per year, 10-200)", value="55")
    debt = TextInput(title="Debt ratio (0-1)", value="0.35")
    years = TextInput(title="Years employed (0-40)", value="6")
    threshold = Slider(title="Decision threshold (refuse if p at or above this)",
                       start=0.01, end=0.99, value=0.5, step=0.01)
    predict_btn = Button(label="Predict", button_type="primary")
    status = status_div()

    result = facts_table({"probability": "not predicted yet"})
    contrib_src = ColumnDataSource(dict(term=[], value=[]))
    pos_src = ColumnDataSource(dict(s=[], p=[]))
    here_src = ColumnDataSource(dict(s=[], p=[]))
    thr_src = ColumnDataSource(dict(s=[], p=[]))

    contrib = figure(title="Contribution to score", height=280,
                     x_axis_label="contribution to score", y_range=[], tools="")
    contrib.hbar(y="term", right="value", height=0.6, source=contrib_src, color=COLORS["truth"])

    position = figure(title="Probability curve and threshold", height=320,
                      x_axis_label="score s", y_axis_label="probability p", y_range=(0, 1))
    position.line("s", "p", source=pos_src, color=COLORS["truth"], legend_label="Logistic curve")
    position.scatter("s", "p", source=here_src, size=14, color=COLORS["highlight"],
                     legend_label="This applicant")
    position.line("s", "p", source=thr_src, color=COLORS["highlight2"], line_dash="dashed",
                  legend_label="Threshold")

    state = {"parsed": None}  # last valid applicant vector, reused when weights or threshold move

    def show(z):
        """Draw the prediction for standardised applicant z with the shared weights."""
        w = engine.current_weights(storage)
        out = engine.predict_applicant(z, w, float(threshold.value))
        terms = out["contributions"]
        names = list(terms.keys())
        contrib.y_range.factors = names[::-1]
        contrib_src.data = dict(term=names, value=[terms[k] for k in names])
        result.source.data = facts({
            "probability": round(out["probability"], 3),
            "decision": out["decision"],
            "threshold used": round(out["threshold"], 2),
        })
        grid = np.linspace(-8, 8, 200)
        pos_src.data = dict(s=grid, p=1.0 / (1.0 + np.exp(-grid)))
        here_src.data = dict(s=[out["score"]], p=[out["probability"]])
        thr_src.data = dict(s=[-8.0, 8.0], p=[float(threshold.value)] * 2)
        # The status line carries the probability too: the result table is not text a reader of the
        # layout sees, so a change of the shared weights must also reach a Div.
        status.text = ok(f"Prediction ready: probability {out['probability']:.3f}, decision {out['decision']}.")

    def predict():
        z, err = engine.parse_applicant(income.value, debt.value, years.value)
        if err:
            result.source.data = facts({"error": err})
            status.text = error(err)
            contrib_src.data = dict(term=[], value=[])
            here_src.data = dict(s=[], p=[])
            state["parsed"] = None
            return
        state["parsed"] = z
        show(z)

    def follow_shared(weights=None):
        """Redraw with the shared weights when a prediction exists."""
        if state["parsed"] is not None:
            show(state["parsed"])

    predict_btn.on_click(predict)
    threshold.on_change("value", lambda attr, old, new: follow_shared())
    engine.subscribe(follow_shared)
    panel = control_panel(
        ("Applicant", [income, debt, years, predict_btn]),
        ("Decision", [threshold, status]),
    )
    layout = tab_layout(panel, column(contrib, position, sizing_mode="stretch_width"), result,
                        intro="Enter one applicant's details and get a probability and a decision.")
    return layout, {"predict": predict, "train": predict, "refresh": predict}
