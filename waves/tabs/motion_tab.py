"""Motion tab: travelling wave animation and a marked point's up-and-down graph."""

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Select, Slider
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, DIAGNOSTIC_HEIGHT, MAIN_HEIGHT, section_label

from engine.check_input import validate_slider
from engine.wave import x_grid
from tabs._common import COLORS, guarded, new_status, show_error, show_ok

TAB = {"id": "motion", "title": "Motion", "order": 2}

FRAME_MS = 100
PERIOD_SAMPLES = 200


def motion_tab_layout(engine, storage):
    """Build the tab. Returns (layout, actions)."""
    status = new_status()
    x = x_grid()
    state = {"index": 0, "playing": False, "callback": None}

    travel_src = ColumnDataSource(data={"x": x, "y": np.zeros_like(x)})
    marked_src = ColumnDataSource(data={"x": [0.0], "y": [0.0]})
    point_src = ColumnDataSource(data={"t": [0.0], "y": [0.0]})

    playback = Select(title="Playback speed", value="1.0",
                      options=["0.1", "0.25", "0.5", "1.0"])
    marked = Slider(start=0.0, end=5.0, value=1.0, step=0.05, title="Marked point x (m)")
    play = Button(label="Play / Pause", button_type="primary")
    amp = Slider(start=0.1, end=2.0, value=1.0, step=0.05, title="Amplitude (m)")
    wl = Slider(start=0.5, end=5.0, value=2.0, step=0.05, title="Wavelength (m)")
    fr = Slider(start=0.1, end=3.0, value=0.5, step=0.05, title="Frequency (Hz)")

    p_travel = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width",
                      title="Where is the wave now?", x_axis_label="x (m)",
                      y_axis_label="displacement y (m)")
    p_travel.line("x", "y", source=travel_src, line_width=3, color=COLORS["wave1"],
                  legend_label="wave")
    p_travel.scatter("x", "y", source=marked_src, size=12, color=COLORS["sum"],
                     legend_label="marked point")

    p_point = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width",
                     title="Marked point over time", x_axis_label="t (s)",
                     y_axis_label="displacement y (m)")
    p_point.line("t", "y", source=point_src, line_width=3, color=COLORS["wave2"],
                 legend_label="marked point")

    def current_params():
        vals = {"amplitude": amp.value, "wavelength": wl.value, "frequency": fr.value}
        for name, value in vals.items():
            ok_flag, msg = validate_slider(name, value)
            if not ok_flag:
                raise ValueError(msg)
        return vals

    def redraw_snapshot():
        params = current_params()
        t_now = state["index"] * FRAME_MS / 1000.0 * float(playback.value)
        y = engine.travelling(params["amplitude"], params["wavelength"],
                              params["frequency"], 0.0, x, t_now)
        travel_src.data = {"x": x, "y": y}
        x0 = float(marked.value)
        y0 = float(engine.travelling(params["amplitude"], params["wavelength"],
                                     params["frequency"], 0.0, x0, t_now))
        marked_src.data = {"x": [x0], "y": [y0]}

    def redraw_point():
        params = current_params()
        t_grid = np.linspace(0.0, 2.0 / params["frequency"], PERIOD_SAMPLES)
        y = engine.marked_point({"amplitude": params["amplitude"],
                                 "wavelength": params["wavelength"],
                                 "frequency": params["frequency"]},
                                float(marked.value), t_grid)
        point_src.data = {"t": t_grid, "y": y}

    def refresh():
        redraw_snapshot()
        redraw_point()
        params = current_params()
        show_ok(status, f"v = {engine.speed(params['wavelength'], params['frequency']):.3f} m/s")

    def tick():
        state["index"] += 1
        try:
            redraw_snapshot()
        except ValueError as exc:
            show_error(status, str(exc))
            stop()

    def start():
        if state["callback"] is None:
            state["callback"] = curdoc_add(tick)

    def stop():
        if state["callback"] is not None:
            curdoc_remove(state["callback"])
            state["callback"] = None

    def play_toggle():
        state["playing"] = not state["playing"]
        if state["playing"]:
            start()
            show_ok(status, "Playing. The marked point only moves up and down.")
        else:
            stop()
            show_ok(status, "Paused.")

    play.on_click(lambda: guarded(status, play_toggle)())
    for widget in (amp, wl, fr, marked):
        widget.on_change("value", lambda attr, old, new: guarded(status, refresh)())
    playback.on_change("value", lambda attr, old, new: guarded(status, refresh)())

    controls = column(section_label("Playback"), playback, play, marked,
                      section_label("Wave"), amp, wl, fr, status,
                      width=CONTROL_WIDTH + 20)
    main = column(p_travel, section_label("Motion"), p_point, sizing_mode="stretch_width")
    layout = row(controls, main, sizing_mode="stretch_width")
    actions = {"play": play_toggle, "refresh": guarded(status, refresh)}
    refresh()
    return layout, actions


def curdoc_add(func):
    """Register a periodic callback on the current document."""
    from bokeh.io import curdoc
    return curdoc().add_periodic_callback(func, FRAME_MS)


def curdoc_remove(callback):
    """Remove a periodic callback from the current document."""
    from bokeh.io import curdoc
    curdoc().remove_periodic_callback(callback)
