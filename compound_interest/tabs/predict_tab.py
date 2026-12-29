"""Predict tab: learner guesses the final balance, then the answer is revealed."""
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Slider, Button, TextInput, Div, LabelSet
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, COLORS, status_div, ok, error
from engine import calc, checks

TAB = {"id": "predict", "title": "Predict"}

CATEGORIES = ["your guess", "true balance", "straight-line guess"]


def predict_tab_layout(engine, storage):
    """Build the Predict tab and return (layout, actions)."""
    guess = TextInput(title="Your guess for the final balance (currency)", value="1500")
    deposit = Slider(start=0, end=1000000, value=1000, step=100, title="Deposit (currency)")
    rate = Slider(start=0, end=30, value=5, step=0.1, title="Annual interest rate (%)")
    years = Slider(start=1, end=50, value=10, step=1, title="Years")
    reveal = Button(label="Reveal the answer", button_type="primary")
    status = status_div()
    summary = Div(text="")

    src = ColumnDataSource(data=dict(value=list(CATEGORIES), amount=[0.0, 0.0, 0.0],
                                     label=["0.00", "0.00", "0.00"]))

    main = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width", x_range=list(CATEGORIES),
                  y_range=(0, 1000), title="Your guess versus the true balance",
                  y_axis_label="Amount (currency)")
    main.vbar(x="value", top="amount", width=0.6, source=src, color=COLORS[0])
    main.add_layout(LabelSet(x="value", y="amount", text="label", source=src,
                             text_align="center", y_offset=4))

    def refresh():
        """Reveal: parse the guess and show the true and straight-line values as bar heights."""
        try:
            P = float(deposit.value)
            n = int(years.value)
            r = float(rate.value)
            g_text = guess.value.strip()
            if g_text == "":
                raise ValueError("Type a guess first, for example 1500.")
            checks.validate_inputs(guess=g_text)
            g = float(g_text)
            true_bal = calc.fv_lump(P, r, n)
            straight = calc.fv_simple(P, r, n)
            heights = [g, true_bal, straight]
            top = max(heights + [1.0])
            main.y_range.end = top * 1.15
            src.data = dict(value=list(CATEGORIES), amount=heights,
                            label=[f"{h:.2f}" for h in heights])
            summary.text = (f"<p>True balance: {true_bal:.2f}. Your guess: {g:.2f}. "
                            f"Straight-line guess: {straight:.2f}.</p>")
            status.text = ok("Answer revealed.")
        except ValueError as exc:
            status.text = error(str(exc))

    def on_change(attr, old, new):
        refresh()

    for w in (deposit, rate, years):
        w.on_change("value", on_change)
    reveal.on_click(refresh)

    controls = column(guess, deposit, rate, years, reveal, status, width=CONTROL_WIDTH + 20)
    layout = row(controls, column(main, summary, sizing_mode="stretch_width"), sizing_mode="stretch_width")
    return layout, {"reveal": refresh, "refresh": refresh}
