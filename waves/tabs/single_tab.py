"""Single wave tab: amplitude, wavelength and frequency of one travelling wave."""

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, FactorRange, Slider
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, DIAGNOSTIC_HEIGHT, MAIN_HEIGHT, section_label

from engine.check_input import validate_slider
from engine.wave import x_grid
from tabs._common import COLORS, guarded, new_status, show_error, show_ok

TAB = {"id": "single", "title": "Single wave", "order": 1}


def single_tab_layout(engine, storage):
    """Build the tab. Returns (layout, actions)."""
    status = new_status()
    x = x_grid()
    shape_src = ColumnDataSource(data={"x": x, "y": np.zeros_like(x)})
    speed_src = ColumnDataSource(data={"quantity": ["v displayed", "f × λ"],
                                       "value": [0.0, 0.0]})

    amp = Slider(start=0.1, end=2.0, value=1.0, step=0.05, title="Amplitude (m)")
    wl = Slider(start=0.5, end=5.0, value=2.0, step=0.05, title="Wavelength (m)")
    fr = Slider(start=0.1, end=3.0, value=0.5, step=0.05, title="Frequency (Hz)")

    p_wave = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width",
                    title="Wave shape at t = 0", x_axis_label="x (m)",
                    y_axis_label="displacement y (m)")
    p_wave.line("x", "y", source=shape_src, line_width=3, color=COLORS["wave1"],
                legend_label="wave")

    p_speed = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width",
                     x_range=FactorRange(factors=["v displayed", "f × λ"]),
                     title="Does v equal f times wavelength?", y_axis_label="value (m/s)")
    p_speed.vbar(x="quantity", top="value", width=0.5, source=speed_src,
                 color=COLORS["sum"])

    def refresh():
        vals = {"amplitude": amp.value, "wavelength": wl.value, "frequency": fr.value}
        for name, value in vals.items():
            ok_flag, msg = validate_slider(name, value)
            if not ok_flag:
                show_error(status, msg)
                return
        y = engine.travelling(vals["amplitude"], vals["wavelength"], vals["frequency"],
                              0.0, x, 0.0)
        shape_src.data = {"x": x, "y": y}
        # Both bars come from the same frequency and wavelength values, in m/s.
        frequency = vals["frequency"]
        wavelength = vals["wavelength"]
        v = engine.speed(wavelength, frequency)
        product = frequency * wavelength
        speed_src.data = {"quantity": ["v displayed", "f × λ"],
                          "value": [v, product]}
        show_ok(status, f"v = {v:.3f} m/s, T = {engine.period(frequency):.3f} s")

    for widget in (amp, wl, fr):
        widget.on_change("value", lambda attr, old, new: guarded(status, refresh)())

    controls = column(section_label("Settings"), amp, wl, fr, status,
                      width=CONTROL_WIDTH + 20)
    main = column(p_wave, section_label("Check"), p_speed, sizing_mode="stretch_width")
    layout = row(controls, main, sizing_mode="stretch_width")
    actions = {"refresh": guarded(status, refresh)}
    refresh()
    return layout, actions
