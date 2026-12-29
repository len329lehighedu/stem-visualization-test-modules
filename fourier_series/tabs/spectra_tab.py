"""Espectros tab: harmonic amplitudes and comparison of the three spectra."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Slider
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, section_label, status_div, ok, error
from engine.check_input import validate_n
from engine import fourier_series as fs
from tabs.style import CURVE

TAB = {"title": "Espectros", "order": 4}

SPECTRUM_N = 50


def spectra_tab_layout(engine, storage):
    """Build the Espectros tab. Returns (layout, actions)."""
    bar_source = ColumnDataSource(data={"n": [], "amplitude": []})
    cmp_source = ColumnDataSource(data={"n": [], "square": [], "triangular": [], "sawtooth": []})
    status = status_div()
    n_slider = Slider(start=1, end=1000, value=10, step=1, title="Armonicos N", width=CONTROL_WIDTH)

    bar_plot = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width", title="Amplitud de cada armonico",
                      x_axis_label="n", y_axis_label="amplitud A_n")
    bar_plot.vbar(x="n", top="amplitude", width=0.8, source=bar_source, color=CURVE["bars"])

    cmp_plot = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width",
                      title="Espectros de las tres ondas", x_axis_label="n", y_axis_label="amplitud A_n",
                      x_axis_type="log", y_axis_type="log")
    cmp_plot.line("n", "square", source=cmp_source, line_color=CURVE["square"], line_width=2, legend_label="cuadrada")
    cmp_plot.line("n", "triangular", source=cmp_source, line_color=CURVE["triangular"], line_width=2,
                  legend_label="triangular")
    cmp_plot.line("n", "sawtooth", source=cmp_source, line_color=CURVE["sawtooth"], line_width=2,
                  legend_label="diente de sierra")

    def refresh():
        try:
            n = validate_n(n_slider.value)
            wave = "square"
            run = engine.compute_run(wave, n, n, 0.5)
            amp = run["amplitude"]
            bar_source.data = {"n": list(range(1, n + 1)), "amplitude": list(amp)}
            n_axis = np.arange(1, SPECTRUM_N + 1)
            spectra = {w: np.abs(fs.coefficients(w, SPECTRUM_N)) for w in fs.WAVES}
            cmp_source.data = {"n": list(n_axis), "square": list(spectra["square"]),
                               "triangular": list(spectra["triangular"]),
                               "sawtooth": list(spectra["sawtooth"])}
            status.text = ok(f"Espectro de la onda cuadrada con N={n}")
        except ValueError as exc:
            status.text = error(str(exc))

    def on_change(attr, old, new):
        refresh()

    n_slider.on_change("value", on_change)

    layout = row(
        column(n_slider, status, width=CONTROL_WIDTH + 20),
        column(bar_plot, section_label("Comparacion de espectros"), cmp_plot, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    return layout, {"refresh": refresh}
