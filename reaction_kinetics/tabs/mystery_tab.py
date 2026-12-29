"""Mystery tab: find the order of a hidden dataset, reveal after choosing."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Div, Select, Button
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, section_label, status_div, ok, error
from engine.mystery import make_mystery, displayed_fields, feedback
from engine.validate import validate_inputs

TAB = {"id": "mystery", "title": "Mystery", "order": 40}

SEED_OPTIONS = [str(i) for i in range(1, 51)]
ANSWER_OPTIONS = {"zero": 0, "first": 1, "second": 2}
CHOICE_PLACEHOLDER = "choose"


def mystery_tab_layout(engine, storage):
    """Build the mystery tab. Returns (layout, actions).

    The hidden answer lives only in the closure dict `state`, never in a data source.
    """
    seed_select = Select(title="Mystery dataset", value="1", options=SEED_OPTIONS,
                         width=CONTROL_WIDTH)
    choose = Select(title="My answer: zero, first or second", value=CHOICE_PLACEHOLDER,
                    options=[CHOICE_PLACEHOLDER] + list(ANSWER_OPTIONS.keys()),
                    width=CONTROL_WIDTH)
    reveal_btn = Button(label="Reveal answer", button_type="primary", width=CONTROL_WIDTH)
    status = status_div()
    feedback_div = Div(text="", width=CONTROL_WIDTH)

    state = {"dataset": None, "revealed": False}

    conc_src = ColumnDataSource(data=dict(t=[], a=[]))
    ln_src = ColumnDataSource(data=dict(t=[], y=[]))
    inv_src = ColumnDataSource(data=dict(t=[], y=[]))

    def make_plot(title, ylabel, height):
        return figure(height=height, sizing_mode="stretch_width", title=title,
                      x_axis_label="time (s)", y_axis_label=ylabel)

    p_conc = make_plot("Unknown [A] against t", "[A] (mol/L)", MAIN_HEIGHT)
    p_conc.scatter(x="t", y="a", source=conc_src, size=6, color="#1f77b4")
    p_ln = make_plot("ln[A] against t", "ln[A]", DIAGNOSTIC_HEIGHT)
    p_ln.scatter(x="t", y="y", source=ln_src, size=6, color="#1f77b4")
    p_inv = make_plot("1/[A] against t", "1/[A] (1/(mol/L))", DIAGNOSTIC_HEIGHT)
    p_inv.scatter(x="t", y="y", source=inv_src, size=6, color="#1f77b4")

    def refresh():
        """Load the selected dataset; the hidden answer is kept back until reveal."""
        seed = int(seed_select.value)
        try:
            validate_inputs()
            dataset = make_mystery(seed)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        state["dataset"] = dataset
        state["revealed"] = False
        shown = displayed_fields(dataset)
        conc_src.data = dict(t=shown["t"], a=shown["A"])
        ln_y = np.log(np.maximum(shown["A"], 1e-6))
        inv_y = 1.0 / np.maximum(shown["A"], 1e-6)
        ln_src.data = dict(t=shown["t"], y=ln_y)
        inv_src.data = dict(t=shown["t"], y=inv_y)
        feedback_div.text = ""
        choose.value = CHOICE_PLACEHOLDER
        status.text = ok("New mystery dataset loaded. Choose an order, then reveal.")

    def reveal():
        """Reveal the hidden order and compare it with the learner's choice."""
        dataset = state["dataset"]
        if dataset is None:
            status.text = error("Load a mystery dataset first.")
            return
        if choose.value == CHOICE_PLACEHOLDER:
            feedback_div.text = ""
            status.text = error("Choose zero, first or second order before revealing.")
            return
        order = ANSWER_OPTIONS[choose.value]
        state["revealed"] = True
        feedback_div.text = f"<b>{feedback(order, dataset)}</b>"
        status.text = ok("Answer revealed.")

    seed_select.on_change("value", lambda attr, old, new: refresh())
    reveal_btn.on_click(reveal)

    layout = row(
        column(seed_select, choose, reveal_btn, feedback_div, status, width=CONTROL_WIDTH + 20),
        column(p_conc, section_label("Linearized views"),
               row(p_ln, p_inv, sizing_mode="stretch_width"), sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    refresh()
    return layout, {"reveal": reveal, "refresh": refresh}
