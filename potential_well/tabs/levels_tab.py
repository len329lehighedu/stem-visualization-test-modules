"""Levels and waves tab: energy levels, every wave function on its level, and the chosen state."""

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Range1d, Slider, TextInput
from bokeh.plotting import figure

from engine.validate import validate_inputs
from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, section_label, status_div, ok, error
from tabs.style import COLORS

TAB = {"id": "levels", "title": "Levels and waves", "order": 1}

GRID_POINTS = 2000
# The tallest drawn wave takes this share of the top level's energy, so the
# waves stay readable on the level diagram. Display only; psi itself is unchanged.
WAVE_SHARE = 0.35


def levels_tab_layout(engine, storage):
    """Build the Levels tab. Returns (layout, actions)."""
    status = status_div()
    depth = Slider(start=0.05, end=100.0, value=5.0, step=0.05, title="Well depth V0 (eV)", width=CONTROL_WIDTH)
    width = Slider(start=0.1, end=3.0, value=0.5, step=0.01, title="Well width L (nm)", width=CONTROL_WIDTH)
    state = Slider(start=1, end=60, value=1, step=1, title="State n", width=CONTROL_WIDTH)
    level_count = TextInput(title="Bound states N (read-only)", value="", disabled=True, width=CONTROL_WIDTH)

    wall_src = ColumnDataSource(data=dict(x=[], y=[]))
    levels_src = ColumnDataSource(data=dict(x0=[], x1=[], y=[]))
    waves_src = ColumnDataSource(data=dict(xs=[], ys=[]))
    psi_src = ColumnDataSource(data=dict(x=[], y=[]))

    levels_plot = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width",
                         x_range=Range1d(-1.5, 1.5),
                         title="Energy levels and wave functions",
                         x_axis_label="position x (nm)", y_axis_label="energy E (eV) above the well bottom")
    levels_plot.line(x="x", y="y", source=wall_src, color=COLORS["wall"], line_width=2,
                     legend_label="potential V(x)")
    levels_plot.segment(x0="x0", y0="y", x1="x1", y1="y", source=levels_src, color=COLORS["level"],
                        line_width=3, legend_label="energy levels")
    levels_plot.multi_line(xs="xs", ys="ys", source=waves_src, color=COLORS["wave"], line_width=2,
                           legend_label="wave function on its level (display scale)")
    levels_plot.legend.location = "top_right"

    psi_plot = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width",
                      title="Wave function of the chosen state",
                      x_axis_label="position x (nm)", y_axis_label="psi_n(x) (nm^-1/2)")
    psi_plot.line(x="x", y="y", source=psi_src, color=COLORS["wave"], line_width=2)

    def solve_current():
        """Validate the sliders and return (V0, L, n, solution) or raise ValueError."""
        V0, L, n = validate_inputs(depth.value, width.value, state.value)
        solution = storage.get((V0, L))
        if solution is None:
            solution = engine.solve(V0, L)
            storage[(V0, L)] = solution
        return V0, L, n, solution

    def refresh():
        """Redraw the level diagram, every wave on its level, the chosen state and the level count."""
        try:
            V0, L, n, solution = solve_current()
        except ValueError as exc:
            status.text = error(str(exc))
            return
        state.end = solution.N
        if state.value != n:
            # The state points past the last level: move it back; the nested refresh redraws.
            state.value = n
            return
        E = solution.energies
        half = L / 2.0
        span = max(1.5, half + 0.5)
        levels_plot.x_range.start = -span
        levels_plot.x_range.end = span
        level_count.value = str(solution.N)

        levels_src.data = dict(x0=[-half] * solution.N, x1=[half] * solution.N, y=list(E))
        wall_src.data = dict(x=[-span, -half, -half, half, half, span],
                             y=[V0, V0, 0.0, 0.0, V0, V0])

        x = np.linspace(-span, span, GRID_POINTS)
        scale = WAVE_SHARE * float(E[-1]) / solution.N
        xs, ys = [], []
        for m in range(1, solution.N + 1):
            psi = engine.wavefunction(solution, m, x)
            peak = float(np.max(np.abs(psi)))
            xs.append(x)
            ys.append(E[m - 1] + scale * psi / peak)
        waves_src.data = dict(xs=xs, ys=ys)

        psi_n = engine.wavefunction(solution, n, x)
        psi_src.data = dict(x=x, y=psi_n)
        # Sign changes of psi_n are its nodes; the tiny-value filter drops round-off near zero.
        nonzero = psi_n[np.abs(psi_n) > 1e-12]
        nodes = int(np.sum(np.diff(np.sign(nonzero)) != 0))
        parity = "even" if solution.parity[n - 1] == 1 else "odd"
        psi_plot.title.text = f"State n = {n}: {nodes} nodes, {parity} parity"
        levels_plot.title.text = f"V0 = {V0:.2f} eV, L = {L:.2f} nm, N = {solution.N} states"
        status.text = ok(f"{solution.N} bound states computed")

    def train():
        """Action for the button-style refresh: recompute the current run."""
        refresh()

    def on_slider(attr, old, new):
        refresh()

    depth.on_change("value", on_slider)
    width.on_change("value", on_slider)
    state.on_change("value", on_slider)

    controls = column(section_label("Controls"), depth, width, state, level_count, status,
                      width=CONTROL_WIDTH + 20)
    layout = row(
        controls,
        column(levels_plot, section_label("Wave function"), psi_plot, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    refresh()
    return layout, {"train": train, "refresh": refresh}
