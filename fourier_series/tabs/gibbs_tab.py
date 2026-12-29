"""Gibbs tab: zoom on the jump, overshoot versus N, MSE versus N and error near the jump."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Select, Slider
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, section_label, status_div, ok, error
from engine.check_input import validate_n, validate_zoom
from engine import fourier_series as fs
from tabs.style import CURVE

TAB = {"title": "Gibbs", "order": 3}

MSE_N = (1, 2, 5, 10, 50, 100, 1000)
ZOOM_POINTS = fs.ZOOM_MIN_POINTS
MSE_GRID_POINTS = 20001


def gibbs_tab_layout(engine, storage):
    """Build the Gibbs tab. Returns (layout, actions)."""
    zoom_source = ColumnDataSource(data={"x": [], "target": [], "approx": []})
    over_source = ColumnDataSource(data={"n": [], "fraction": []})
    mse_source = ColumnDataSource(data={"n": [], "mse": []})
    err_source = ColumnDataSource(data={"x": [], "error": []})
    status = status_div()
    message = status_div()

    wave_select = Select(title="Onda", value="square", options=list(fs.WAVES), width=CONTROL_WIDTH)
    n_slider = Slider(start=1, end=1000, value=10, step=1, title="Armonicos N", width=CONTROL_WIDTH)
    zoom_slider = Slider(start=0.05, end=1.0, value=0.5, step=0.01, title="Semiancho del zoom (rad)",
                         width=CONTROL_WIDTH)
    update_btn = Button(label="Actualizar", button_type="primary", width=CONTROL_WIDTH)

    zoom_plot = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width", title="Zoom sobre el salto",
                       x_axis_label="x (rad)", y_axis_label="onda")
    zoom_plot.line("x", "target", source=zoom_source, line_color=CURVE["target"], line_width=2,
                   legend_label="ideal")
    zoom_plot.line("x", "approx", source=zoom_source, line_color=CURVE["approx"], line_width=2,
                   legend_label="suma parcial")

    overshoot_plot = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width",
                            title="Sobreimpulso frente a N", x_axis_label="N",
                            y_axis_label="sobreimpulso (fraccion del salto)", x_axis_type="log")
    overshoot_plot.line("n", "fraction", source=over_source, line_color=CURVE["overshoot"], line_width=2)
    overshoot_plot.scatter("n", "fraction", source=over_source, color=CURVE["overshoot"], size=6)

    mse_plot = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width", title="Error medio cuadratico",
                      x_axis_label="N", y_axis_label="MSE", x_axis_type="log", y_axis_type="log")
    mse_plot.line("n", "mse", source=mse_source, line_color=CURVE["mse"], line_width=2)
    mse_plot.scatter("n", "mse", source=mse_source, color=CURVE["mse"], size=6)

    error_plot = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width", title="Error cerca del salto",
                        x_axis_label="x (rad)", y_axis_label="error")
    error_plot.line("x", "error", source=err_source, line_color=CURVE["error"], line_width=2)

    def update():
        try:
            n = validate_n(n_slider.value)
            zoom = validate_zoom(zoom_slider.value)
            wave = wave_select.value
            # Own grid around the jump: the engine grid stops at +pi, so the right side of the jump would be cut.
            xz = np.linspace(np.pi - zoom, np.pi + zoom, ZOOM_POINTS)
            tgt = fs.target(wave, xz)
            approx = fs.partial_sum(wave, n, xz)
            zoom_source.data = {"x": xz, "target": tgt, "approx": approx}
            err_source.data = {"x": xz, "error": tgt - approx}
            table = fs.overshoot_table(wave)
            over_source.data = {"n": table["n"], "fraction": table["fraction"]}
            grid = np.linspace(-np.pi, np.pi, MSE_GRID_POINTS)
            mse_source.data = {"n": list(MSE_N), "mse": [fs.mse(wave, k, grid) for k in MSE_N]}
            if wave == "triangular":
                # Triangular is continuous: no jump, overshoot readout is 0.
                message.text = ok("La onda triangular es continua: no tiene salto, el sobreimpulso es 0.")
            else:
                message.text = ""
            status.text = ok(f"Onda {wave}, N={n}, semiancho {zoom:.2f} rad")
        except ValueError as exc:
            status.text = error(str(exc))

    update_btn.on_click(update)

    layout = row(
        column(wave_select, n_slider, zoom_slider, update_btn, status, message, width=CONTROL_WIDTH + 20),
        column(zoom_plot, section_label("Diagnosticos"),
               row(overshoot_plot, mse_plot, sizing_mode="stretch_width"), error_plot,
               sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    # The tab draws its default result when opened; later changes wait for the Update button.
    return layout, {"update": update, "refresh": update}
