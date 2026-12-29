"""Armónicos tab: partial sums, harmonic curves and remaining error."""
from bokeh.layouts import column, row
from bokeh.models import CheckboxGroup, ColumnDataSource, Select, Slider
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, section_label, status_div, ok, error
from engine.check_input import validate_n
from engine import fourier_series as fs
from tabs.style import CURVE

TAB = {"title": "Armónicos", "order": 2}

SHOW_CHOICES = ("first 5 harmonics shown", "first 10 harmonics shown", "none shown")


def harmonics_tab_layout(engine, storage):
    """Build the Armónicos tab. Returns (layout, actions)."""
    approx_source = ColumnDataSource(data={"x": [], "target": [], "approx": [], "approx_compare": []})
    harm_source = ColumnDataSource(data={"x": [], "y": [], "label": []})
    error_source = ColumnDataSource(data={"x": [], "error": []})
    status = status_div()

    wave_select = Select(title="Onda", value="square", options=list(fs.WAVES), width=CONTROL_WIDTH)
    n_slider = Slider(start=1, end=1000, value=10, step=1, title="Armonicos N", width=CONTROL_WIDTH)
    n_compare = Slider(start=1, end=1000, value=50, step=1, title="Comparar con N", width=CONTROL_WIDTH)
    show_select = Select(title="Armonicos mostrados", value=SHOW_CHOICES[0], options=list(SHOW_CHOICES),
                         width=CONTROL_WIDTH)
    harm_checks = CheckboxGroup(labels=[f"n = {k}" for k in range(1, 11)], active=[0, 1, 2, 3, 4],
                                width=CONTROL_WIDTH)

    approx_plot = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width", title="Suma parcial frente a la onda",
                         x_axis_label="x (rad)", y_axis_label="onda")
    approx_plot.multi_line("x", "y", source=harm_source, line_color=CURVE["harmonic"], line_width=1,
                           line_alpha=0.6)
    approx_plot.line("x", "target", source=approx_source, line_color=CURVE["target"], line_width=2,
                     legend_label="ideal")
    approx_plot.line("x", "approx", source=approx_source, line_color=CURVE["approx"], line_width=2,
                     legend_label="N")
    approx_plot.line("x", "approx_compare", source=approx_source, line_color=CURVE["compare"], line_width=2,
                     legend_label="N comparado")

    error_plot = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width", title="Error restante",
                        x_axis_label="x (rad)", y_axis_label="error")
    error_plot.line("x", "error", source=error_source, line_color=CURVE["error"], line_width=2)

    def visible_harmonics():
        if show_select.value == "none shown":
            return []
        limit = 10 if show_select.value == "first 10 harmonics shown" else 5
        return [i for i in harm_checks.active if i < limit]

    def refresh():
        try:
            n = validate_n(n_slider.value)
            nc = validate_n(n_compare.value)
            run = engine.compute_run(wave_select.value, n, nc, 0.5)
            approx_source.data = {"x": run["x"], "target": run["target"], "approx": run["approx"],
                                  "approx_compare": run["approx_compare"]}
            error_source.data = {"x": run["x"], "error": run["error"]}
            ys, labels = [], []
            for i in visible_harmonics():
                if i < len(run["harmonics"]):
                    ys.append(run["harmonics"][i])
                    labels.append(f"n = {i + 1}")
            harm_source.data = {"x": [run["x"]] * len(ys), "y": ys, "label": labels}
            status.text = ok(f"N={n}, comparado con N={nc}")
        except ValueError as exc:
            status.text = error(str(exc))

    def on_change(attr, old, new):
        refresh()

    wave_select.on_change("value", on_change)
    n_slider.on_change("value", on_change)
    n_compare.on_change("value", on_change)
    show_select.on_change("value", on_change)
    harm_checks.on_change("active", on_change)

    layout = row(
        column(wave_select, n_slider, n_compare, show_select, harm_checks, status, width=CONTROL_WIDTH + 20),
        column(approx_plot, section_label("Error restante"), error_plot, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    return layout, {"refresh": refresh}
