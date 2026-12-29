"""Predict tab: guess the small-angle error at 120 degrees, then reveal the true value."""
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Div, Slider, Button
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, status_div, ok, error
from plot_colors import SERIES

TAB = {"title": "Predict", "order": 4}

INTRO = ("Guess the percent error of the small-angle formula at 120\u00b0, then reveal the "
         "true value.")
REFERENCE_LENGTH = 1.0
REFERENCE_ANGLE = 120.0


def predict_tab_layout(engine, storage):
    """Build the Predict tab; returns (layout, actions)."""
    guess = Slider(start=-50, end=0, value=-25, step=0.5,
                   title="Your guess of the error at 120\u00b0 (%)", width=CONTROL_WIDTH)
    button = Button(label="Reveal", button_type="primary", width=CONTROL_WIDTH)
    status = status_div()
    intro = Div(text=f"<p>{INTRO}</p>", width=CONTROL_WIDTH)

    src = ColumnDataSource(data={"label": ["your guess", "true error"],
                                 "value": [0.0, 0.0],
                                 "color": [SERIES["guess"], SERIES["error"]]})
    p = figure(x_range=["your guess", "true error"], height=MAIN_HEIGHT,
               title="Your guess versus the real error at 120\u00b0", toolbar_location=None,
               sizing_mode="stretch_width")
    p.vbar(x="label", top="value", width=0.5, color="color", source=src)
    p.yaxis.axis_label = "error (%)"

    def reveal():
        try:
            guess_val = float(guess.value)
            actual = engine.percent_error(REFERENCE_LENGTH, REFERENCE_ANGLE)
            src.data = {"label": ["your guess", "true error"],
                        "value": [guess_val, actual],
                        "color": [SERIES["guess"], SERIES["error"]]}
            status.text = ok(
                f"The real error at 120\u00b0 is {actual:.1f}%, not within 1%. "
                "The 1% limit is reached near 23 degrees.")
        except ValueError as exc:
            status.text = error(str(exc))

    def refresh():
        pass

    button.on_click(reveal)

    layout = row(
        column(intro, guess, button, status, width=CONTROL_WIDTH + 20),
        column(p, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    return layout, {"reveal": reveal, "refresh": refresh}
