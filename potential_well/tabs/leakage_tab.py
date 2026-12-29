"""Leakage tab: probability density, turning points and penetration depth."""

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Slider, Span, Label
from bokeh.plotting import figure

from engine.validate import validate_inputs
from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, section_label, status_div, ok, error
from tabs.style import COLORS

TAB = {"id": "leakage", "title": "Leakage", "order": 2}


def leakage_tab_layout(engine, storage):
    """Build the Leakage tab. Returns (layout, actions)."""
    status = status_div()
    depth = Slider(start=0.05, end=100.0, value=5.0, step=0.05, title="Well depth V0 (eV)", width=CONTROL_WIDTH)
    width = Slider(start=0.1, end=3.0, value=0.5, step=0.01, title="Well width L (nm)", width=CONTROL_WIDTH)
    state = Slider(start=1, end=60, value=1, step=1, title="State n", width=CONTROL_WIDTH)

    density_src = ColumnDataSource(data=dict(x=[], y=[]))
    shade_src = ColumnDataSource(data=dict(x=[], lower=[], upper=[]))
    penetration_src = ColumnDataSource(data=dict(E=[], delta=[]))
    markers_src = ColumnDataSource(data=dict(E=[], delta=[]))

    density_plot = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width",
                          title="Probability density",
                          x_axis_label="position x (nm)", y_axis_label="|psi_n|^2 (nm^-1)")
    density_plot.line(x="x", y="y", source=density_src, color=COLORS["wave"], line_width=2, legend_label="|psi_n|^2")
    density_plot.varea(x="x", y1="lower", y2="upper", source=shade_src, fill_color=COLORS["shade"],
                       fill_alpha=0.35, legend_label="outside the well")
    density_plot.legend.location = "top_right"
    turn_left = Span(location=-0.25, dimension="height", line_color=COLORS["turning"], line_dash="dotted", line_width=2)
    turn_right = Span(location=0.25, dimension="height", line_color=COLORS["turning"], line_dash="dotted", line_width=2)
    density_plot.add_layout(turn_left)
    density_plot.add_layout(turn_right)
    p_out_label = Label(x=0, y=0, text="", text_color=COLORS["shade"], text_font_size="11pt",
                        x_units="data", y_units="data")
    density_plot.add_layout(p_out_label)

    penetration_plot = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width",
                              title="Penetration depth versus energy",
                              x_axis_label="energy E (eV)", y_axis_label="penetration depth delta (nm)")
    penetration_plot.line(x="E", y="delta", source=penetration_src, color=COLORS["wave"], line_width=2)
    penetration_plot.scatter(x="E", y="delta", source=markers_src, color=COLORS["level"], size=8)

    def solve_current():
        V0, L, n = validate_inputs(depth.value, width.value, state.value)
        solution = storage.get((V0, L))
        if solution is None:
            solution = engine.solve(V0, L)
            storage[(V0, L)] = solution
        return V0, L, n, solution

    def refresh():
        """Redraw the density, shading, outside probability and penetration curve."""
        try:
            V0, L, n, solution = solve_current()
        except ValueError as exc:
            status.text = error(str(exc))
            return
        state.end = solution.N
        if state.value > solution.N:
            state.value = solution.N
            n = solution.N
        half = L / 2.0
        extent = half + min(30.0, 6.0 / max(solution.kappa(solution.energies[n - 1]), 1e-6))
        x = np.linspace(-extent, extent, 2000)
        psi = engine.wavefunction(solution, n, x)
        density = psi * psi
        density_src.data = dict(x=x, y=density)

        outside_mask = np.abs(x) > half
        shade_src.data = dict(x=x, lower=np.zeros_like(x), upper=np.where(outside_mask, density, 0.0))
        turn_left.location = -half
        turn_right.location = half

        p_out = engine.outside_probability(solution, n)
        y_top = float(np.max(density)) if density.size else 1.0
        p_out_label.x = half + 0.02 * extent
        p_out_label.y = 0.6 * y_top
        p_out_label.text = f"P_out = {p_out:.4f}"

        E_curve, delta_curve, level_E, level_delta = engine.penetration_curve(V0, L)
        penetration_src.data = dict(E=E_curve, delta=delta_curve)
        markers_src.data = dict(E=level_E, delta=level_delta)
        density_plot.title.text = f"State n = {n}: P_out = {p_out:.4f}"
        penetration_plot.title.text = f"Penetration depth, V0 = {V0:.2f} eV, L = {L:.2f} nm"
        status.text = ok(f"Leakage for state {n}: P_out = {p_out:.4f}")

    def train():
        refresh()

    def on_slider(attr, old, new):
        refresh()

    depth.on_change("value", on_slider)
    width.on_change("value", on_slider)
    state.on_change("value", on_slider)

    controls = column(section_label("Controls"), depth, width, state, status, width=CONTROL_WIDTH + 20)
    layout = row(
        controls,
        column(density_plot, section_label("Penetration"), penetration_plot, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    refresh()
    return layout, {"train": train, "refresh": refresh}
