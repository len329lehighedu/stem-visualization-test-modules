"""Guess tab: guess linear or square root, then reveal the measured ratio."""

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Select
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, DIAGNOSTIC_HEIGHT, COLORS, section_label, status_div, ok
from tabs.simulate_tab import N_STEPS, SEED

TAB = {"title": "Guess", "order": 3}
GUESS_T = 50


def guess_tab_layout(engine, storage):
    """Build the guess tab; return (layout, actions)."""
    status = status_div()
    choice = Select(title="Spread grows as", value="linear",
                    options=[("linear", "linear"), ("square root", "square root")],
                    width=CONTROL_WIDTH)
    reveal_btn = Button(label="Reveal", width=CONTROL_WIDTH // 2)
    src = ColumnDataSource(data={"quantity": ["your guess", "measured ratio", "theory"],
                                 "ratio": [2.0, 0.0, float(np.sqrt(2))]})
    plot = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width",
                  x_range=["your guess", "measured ratio", "theory"],
                  title="Ratio RMS(2t) / RMS(t)", y_axis_label="ratio")
    plot.vbar(x="quantity", top="ratio", width=0.6, source=src, color=COLORS["train"])

    def _guess_value():
        """Return the ratio implied by the learner's choice."""
        return 2.0 if choice.value == "linear" else float(np.sqrt(2))

    def refresh():
        """Show the guess bar before reveal, using the stored run for theory."""
        src.data = {"quantity": ["your guess", "measured ratio", "theory"],
                    "ratio": [_guess_value(), 0.0, float(np.sqrt(2))]}

    def reveal():
        """Measure RMS(2t)/RMS(t) on the stored run and show the result."""
        run = storage.get("simulate")
        if run is None:
            positions = engine.simulate(1000, 1.0, N_STEPS, SEED)
            run = {"positions": positions, "s": 1.0}
            storage["simulate"] = run
        rms = engine.rms_spread(run["positions"])
        measured = engine.guess_ratio(rms, GUESS_T)
        src.data = {"quantity": ["your guess", "measured ratio", "theory"],
                    "ratio": [_guess_value(), measured, float(np.sqrt(2))]}
        status.text = ok(
            f"Measured ratio {measured:.3f}. Doubling the time does not double the spread; "
            f"it multiplies it by about 1.41."
        )

    reveal_btn.on_click(reveal)
    choice.on_change("value", lambda attr, old, new: refresh())

    layout = column(
        section_label("Guess, then test"),
        row(choice, reveal_btn, width=CONTROL_WIDTH * 2 + 40),
        plot,
        status,
        sizing_mode="stretch_width",
    )
    return layout, {"reveal": reveal, "refresh": refresh}
