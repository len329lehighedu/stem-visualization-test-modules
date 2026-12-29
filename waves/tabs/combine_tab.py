"""Combining tab: two waves and their pointwise sum."""

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Slider
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, DIAGNOSTIC_HEIGHT, MAIN_HEIGHT, section_label

from engine.check_input import validate_slider
from engine.wave import x_grid
from tabs._common import COLORS, guarded, new_status, show_error, show_ok

TAB = {"id": "combine", "title": "Combining", "order": 3}


def combine_tab_layout(engine, storage):
    """Build the tab. Returns (layout, actions)."""
    status = new_status()
    x = x_grid()
    comp_src = ColumnDataSource(data={"x": x, "y1": np.zeros_like(x), "y2": np.zeros_like(x)})
    sum_src = ColumnDataSource(data={"x": x, "y": np.zeros_like(x)})

    amp1 = Slider(start=0.1, end=2.0, value=1.0, step=0.05, title="Wave 1 amplitude (m)")
    amp2 = Slider(start=0.0, end=2.0, value=1.0, step=0.05, title="Wave 2 amplitude (m)")
    wl2 = Slider(start=0.5, end=5.0, value=2.0, step=0.05, title="Wave 2 wavelength (m)")
    f2 = Slider(start=0.1, end=3.0, value=0.5, step=0.05, title="Wave 2 frequency (Hz)")
    phase2 = Slider(start=0.0, end=360.0, value=0.0, step=1.0, title="Wave 2 phase (°)")

    p_comp = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width",
                    title="The two waves", x_axis_label="x (m)",
                    y_axis_label="displacement y (m)")
    p_comp.line("x", "y1", source=comp_src, line_width=3, color=COLORS["wave1"],
                legend_label="wave 1")
    p_comp.line("x", "y2", source=comp_src, line_width=3, color=COLORS["wave2"],
                legend_label="wave 2")

    p_sum = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width",
                   title="Their sum", x_axis_label="x (m)",
                   y_axis_label="displacement y (m)")
    p_sum.line("x", "y", source=sum_src, line_width=3, color=COLORS["sum"],
               legend_label="sum")

    def refresh():
        vals = {"amplitude": amp1.value, "amplitude2": amp2.value,
                "wavelength2": wl2.value, "frequency2": f2.value, "phase2": phase2.value}
        for name, value in vals.items():
            ok_flag, msg = validate_slider(name, value)
            if not ok_flag:
                show_error(status, msg)
                return
        wave1 = {"amplitude": amp1.value, "wavelength": 2.0, "frequency": 0.5,
                 "phase_deg": 0.0}
        wave2 = {"amplitude": amp2.value, "wavelength": wl2.value,
                 "frequency": f2.value, "phase_deg": phase2.value}
        y1, y2, y_sum = engine.two_wave_sum(wave1, wave2, x)
        comp_src.data = {"x": x, "y1": y1, "y2": y2}
        sum_src.data = {"x": x, "y": y_sum}
        show_ok(status, f"Peak of sum: {float(np.max(np.abs(y_sum))):.3f} m")

    for widget in (amp1, amp2, wl2, f2, phase2):
        widget.on_change("value", lambda attr, old, new: guarded(status, refresh)())

    controls = column(section_label("Wave 1"), amp1, section_label("Wave 2"),
                      amp2, wl2, f2, phase2, status, width=CONTROL_WIDTH + 20)
    main = column(p_comp, section_label("Sum"), p_sum, sizing_mode="stretch_width")
    layout = row(controls, main, sizing_mode="stretch_width")
    actions = {"refresh": guarded(status, refresh)}
    refresh()
    return layout, actions
