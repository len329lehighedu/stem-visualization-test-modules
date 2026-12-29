"""Compare tab: finite versus infinite well, and the graphical energy condition."""

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Slider
from bokeh.plotting import figure

from engine.validate import validate_inputs
from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, section_label, status_div, ok, error
from tabs.style import COLORS

TAB = {"id": "compare", "title": "Compare", "order": 3}

DEPTH_GRID = np.logspace(np.log10(0.5), np.log10(5000.0), 120)


def compare_tab_layout(engine, storage):
    """Build the Compare tab. Returns (layout, actions)."""
    status = status_div()
    depth = Slider(start=0.05, end=100.0, value=50.0, step=0.05, title="Well depth V0 (eV)", width=CONTROL_WIDTH)
    width = Slider(start=0.1, end=3.0, value=0.5, step=0.01, title="Well width L (nm)", width=CONTROL_WIDTH)

    ratio_src = [ColumnDataSource(data=dict(V0=[], ratio=[])) for _ in range(3)]
    branch_src = ColumnDataSource(data=dict(u=[], tan=[], neg_cot=[], circle=[]))

    ratio_plot = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width", x_axis_type="log",
                        title="E_n / E_n(infinite) versus depth",
                        x_axis_label="well depth V0 (eV)", y_axis_label="E_n / E_n(infinite)")
    colors = [COLORS["level"], COLORS["wave"], COLORS["shade"]]
    for i in range(3):
        ratio_plot.line(x="V0", y="ratio", source=ratio_src[i], color=colors[i], line_width=2,
                        legend_label=f"n = {i + 1}")
    ratio_plot.legend.location = "bottom_right"

    graphical_plot = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width",
                            title="Graphical solution: branches against the circle",
                            x_axis_label="u (dimensionless)", y_axis_label="tan u, -cot u, sqrt(u0^2 - u^2)")
    graphical_plot.line(x="u", y="tan", source=branch_src, color=COLORS["level"], line_width=2, legend_label="tan u")
    graphical_plot.line(x="u", y="neg_cot", source=branch_src, color=COLORS["wave"], line_width=2, legend_label="-cot u")
    graphical_plot.line(x="u", y="circle", source=branch_src, color=COLORS["shade"], line_width=2,
                        legend_label="circle sqrt(u0^2 - u^2)")
    graphical_plot.legend.location = "top_right"

    def solve_current():
        V0, L, _ = validate_inputs(depth.value, width.value, 1)
        return V0, L

    def refresh():
        """Redraw the ratio curves and the graphical branch picture."""
        try:
            V0, L = solve_current()
        except ValueError as exc:
            status.text = error(str(exc))
            return
        ratios = engine.ratio_vs_depth(L, DEPTH_GRID, n_max=3)
        for i in range(3):
            ratio_src[i].data = dict(V0=DEPTH_GRID, ratio=ratios[:, i])
        branches = engine.graphical_branches(V0, L)
        branch_src.data = dict(u=branches["u"], tan=branches["tan"],
                               neg_cot=branches["neg_cot"], circle=branches["circle"])
        graphical_plot.title.text = f"Graphical solution, u0 = {branches['u0']:.3f}"
        status.text = ok(f"Compared at V0 = {V0:.2f} eV, L = {L:.2f} nm")

    def train():
        refresh()

    def on_slider(attr, old, new):
        refresh()

    depth.on_change("value", on_slider)
    width.on_change("value", on_slider)

    controls = column(section_label("Controls"), depth, width, status, width=CONTROL_WIDTH + 20)
    layout = row(
        controls,
        column(ratio_plot, section_label("Energy condition"), graphical_plot, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    refresh()
    return layout, {"train": train, "refresh": refresh}
