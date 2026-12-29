"""Wave types tab: transverse versus longitudinal particle motion."""

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Select, Slider
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, section_label

from engine.check_input import validate_slider
from engine.wave import x_grid
from tabs._common import COLORS, guarded, new_status, show_error, show_ok

TAB = {"id": "types", "title": "Wave types", "order": 4}


def types_tab_layout(engine, storage):
    """Build the tab. Returns (layout, actions)."""
    status = new_status()
    x = x_grid()
    src = ColumnDataSource(data={"x": x, "p": np.zeros_like(x)})

    wave_type = Select(title="Wave type", value="transverse",
                       options=["transverse", "longitudinal"])
    amp = Slider(start=0.1, end=2.0, value=1.0, step=0.05, title="Amplitude (m)")
    wl = Slider(start=0.5, end=5.0, value=2.0, step=0.05, title="Wavelength (m)")
    fr = Slider(start=0.1, end=3.0, value=0.5, step=0.05, title="Frequency (Hz)")

    plot = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width",
                  title="Particle positions at t = 0", x_axis_label="x (m)",
                  y_axis_label="particle position (m)")
    plot.line("x", "p", source=src, line_width=3, color=COLORS["wave1"],
              legend_label="particles")

    def refresh():
        vals = {"amplitude": amp.value, "wavelength": wl.value, "frequency": fr.value}
        for name, value in vals.items():
            ok_flag, msg = validate_slider(name, value)
            if not ok_flag:
                show_error(status, msg)
                return
        p = engine.particle_positions(vals, wave_type.value, x, 0.0)
        src.data = {"x": x, "p": p}
        if wave_type.value == "transverse":
            show_ok(status, "Particles move up and down, across the travel direction.")
        else:
            show_ok(status, "Particles move back and forth, along the travel direction.")

    for widget in (wave_type, amp, wl, fr):
        widget.on_change("value", lambda attr, old, new: guarded(status, refresh)())

    controls = column(section_label("Type"), wave_type, amp, wl, fr, status,
                      width=CONTROL_WIDTH + 20)
    layout = row(controls, column(plot, sizing_mode="stretch_width"),
                 sizing_mode="stretch_width")
    actions = {"refresh": guarded(status, refresh)}
    refresh()
    return layout, actions
