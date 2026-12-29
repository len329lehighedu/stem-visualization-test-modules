"""Standing waves tab: fixed string modes and the resonance curve."""

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Slider
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, DIAGNOSTIC_HEIGHT, MAIN_HEIGHT, section_label

from engine.check_input import validate_slider
from engine.wave import x_grid, STRING_LENGTH
from tabs._common import COLORS, guarded, new_status, show_error, show_ok

TAB = {"id": "standing", "title": "Standing waves", "order": 5}


def standing_tab_layout(engine, storage):
    """Build the tab. Returns (layout, actions)."""
    status = new_status()
    x = x_grid(STRING_LENGTH)
    shape_src = ColumnDataSource(data={"x": x, "y": np.zeros_like(x)})
    res_src = ColumnDataSource(data={"f": [0.1, 3.0], "r": [0.0, 0.0]})

    mode_f = Slider(start=0.1, end=3.0, value=1.0, step=0.05, title="Frequency (Hz)")
    mode_amp = Slider(start=0.1, end=2.0, value=1.0, step=0.05, title="Amplitude (m)")
    draw = Button(label="Draw pattern", button_type="primary")

    p_shape = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width",
                     title="Pattern on a string fixed at both ends",
                     x_axis_label="x (m)", y_axis_label="displacement y (m)")
    p_shape.line("x", "y", source=shape_src, line_width=3, color=COLORS["wave1"],
                 legend_label="standing wave")

    p_res = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width",
                   title="Response against frequency", x_axis_label="frequency (Hz)",
                   y_axis_label="response amplitude (m)")
    p_res.line("f", "r", source=res_src, line_width=3, color=COLORS["sum"],
               legend_label="response")

    def refresh():
        for name, value in (("frequency", mode_f.value), ("amplitude", mode_amp.value)):
            ok_flag, msg = validate_slider(name, value)
            if not ok_flag:
                show_error(status, msg)
                return
        y = engine.standing_pattern(mode_f.value, mode_amp.value)
        shape_src.data = {"x": x, "y": y}
        freqs, resp = engine.resonance_sweep(mode_amp.value)
        res_src.data = {"f": freqs, "r": resp}
        show_ok(status, f"Response at this frequency: "
                        f"{engine.standing_response(mode_f.value, mode_amp.value):.3f} m")

    draw.on_click(lambda: guarded(status, refresh)())
    actions = {"draw": guarded(status, refresh), "refresh": guarded(status, refresh)}
    controls = column(section_label("Settings"), mode_f, mode_amp, draw, status,
                      width=CONTROL_WIDTH + 20)
    main = column(p_shape, section_label("Resonance"), p_res, sizing_mode="stretch_width")
    layout = row(controls, main, sizing_mode="stretch_width")
    refresh()
    return layout, actions
