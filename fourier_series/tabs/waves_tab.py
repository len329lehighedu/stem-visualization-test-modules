"""Ondas tab: choose the target wave and N; shows target and partial sum."""
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Select, Slider
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, section_label, status_div, ok, error
from engine.check_input import validate_n
from engine import fourier_series as fs
from tabs.style import CURVE

TAB = {"title": "Ondas", "order": 1}


def waves_tab_layout(engine, storage):
    """Build the Ondas tab. Returns (layout, actions)."""
    source = ColumnDataSource(data={"x": [], "target": [], "approx": []})
    status = status_div()
    wave_select = Select(title="Onda", value="square", options=list(fs.WAVES), width=CONTROL_WIDTH)
    n_slider = Slider(start=1, end=1000, value=10, step=1, title="Armonicos N", width=CONTROL_WIDTH)

    plot = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width", title="Onda objetivo y suma parcial",
                  x_axis_label="x (rad)", y_axis_label="onda")
    plot.line("x", "target", source=source, line_color=CURVE["target"], line_width=2, legend_label="ideal")
    plot.line("x", "approx", source=source, line_color=CURVE["approx"], line_width=2, legend_label="suma parcial")

    def refresh():
        try:
            n = validate_n(n_slider.value)
            run = engine.compute_run(wave_select.value, n, n, 0.5)
            source.data = {"x": run["x"], "target": run["target"], "approx": run["approx"]}
            status.text = ok(f"Onda {wave_select.value} con N={n}")
        except ValueError as exc:
            status.text = error(str(exc))

    def on_wave(attr, old, new):
        refresh()

    def on_n(attr, old, new):
        refresh()

    wave_select.on_change("value", on_wave)
    n_slider.on_change("value", on_n)
    # Draw the default wave and N as soon as the tab is built, so the plot is not empty on open.
    refresh()

    layout = row(
        column(wave_select, n_slider, status, width=CONTROL_WIDTH + 20),
        column(plot, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    return layout, {"refresh": refresh}
