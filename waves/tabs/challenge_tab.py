"""Challenge tab: predict first, reveal, then match a hidden target wave."""

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Div, Select, Slider
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, section_label

from engine.check_input import validate_slider
from engine.wave import x_grid
from tabs._common import COLORS, guarded, new_status, show_error, show_ok

TAB = {"id": "challenge", "title": "Challenge", "order": 6}

TARGET = {"amplitude": 1.4, "wavelength": 3.0, "frequency": 0.8, "phase_deg": 0.0}
MATCH_THRESHOLD = 0.05
ANSWER = ("Target: amplitude 1.4 m, wavelength 3.0 m, frequency 0.8 Hz. "
          "Taller changes height only; the speed depends on f × λ.")
PREDICTIONS = ["taller and faster", "same speed, taller",
               "same height, faster"]


def challenge_tab_layout(engine, storage):
    """Build the tab. Returns (layout, actions)."""
    status = new_status()
    x = x_grid()
    target_y = engine.travelling(TARGET["amplitude"], TARGET["wavelength"],
                                 TARGET["frequency"], 0.0, x, 0.0)
    src = ColumnDataSource(data={"x": x, "target": target_y,
                                 "mine": np.zeros_like(x)})
    state = {"revealed": False, "guessed": False}

    guess = Select(title="Your prediction", value=PREDICTIONS[0], options=PREDICTIONS)
    reveal = Button(label="Reveal", button_type="primary")
    result = Div(text="", styles={"font-size": "14px", "color": "#2c3e50",
                                  "padding": "6px 0"})
    amp = Slider(start=0.1, end=2.0, value=1.0, step=0.05, title="Amplitude (m)")
    wl = Slider(start=0.5, end=5.0, value=2.0, step=0.05, title="Wavelength (m)")
    fr = Slider(start=0.1, end=3.0, value=0.5, step=0.05, title="Frequency (Hz)")

    plot = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width",
                  title="How close is my wave to the target?", x_axis_label="x (m)",
                  y_axis_label="displacement y (m)")
    plot.line("x", "target", source=src, line_width=3, line_dash="dashed",
              color=COLORS["target"], legend_label="target")
    plot.line("x", "mine", source=src, line_width=3, color=COLORS["wave2"],
              legend_label="my wave")

    def refresh():
        vals = {"amplitude": amp.value, "wavelength": wl.value, "frequency": fr.value}
        for name, value in vals.items():
            ok_flag, msg = validate_slider(name, value)
            if not ok_flag:
                show_error(status, msg)
                return
        mine = engine.travelling(vals["amplitude"], vals["wavelength"], vals["frequency"],
                                 0.0, x, 0.0)
        src.data = {"x": x, "target": target_y, "mine": mine}
        err = engine.match_error(TARGET, {**vals, "phase_deg": 0.0}, x)
        if err < MATCH_THRESHOLD:
            show_ok(status, f"Matched: error {err:.3f} m")
        else:
            show_ok(status, f"Error to target: {err:.3f} m")

    def reveal_answer():
        state["revealed"] = True
        if not state["guessed"]:
            result.text = ("<b>Your prediction:</b> not saved. "
                           "<b>Correct answer:</b> " + ANSWER)
            show_ok(status, "Revealed.")
            return
        result.text = (f"<b>Your prediction:</b> {guess.value}<br>"
                       f"<b>Correct answer:</b> {ANSWER}")
        show_ok(status, "Revealed.")

    def record_guess():
        state["guessed"] = True
        show_ok(status, f"Prediction saved: {guess.value}. Now press Reveal.")

    guess.on_change("value", lambda attr, old, new: guarded(status, record_guess)())
    reveal.on_click(lambda: guarded(status, reveal_answer)())
    for widget in (amp, wl, fr):
        widget.on_change("value", lambda attr, old, new: guarded(status, refresh)())

    controls = column(section_label("Predict"), guess, reveal, section_label("Match"),
                      amp, wl, fr, status, width=CONTROL_WIDTH + 20)
    main = column(result, plot, sizing_mode="stretch_width")
    layout = row(controls, main, sizing_mode="stretch_width")
    actions = {"reveal": reveal_answer, "guess": record_guess,
               "refresh": guarded(status, refresh)}
    refresh()
    return layout, actions
