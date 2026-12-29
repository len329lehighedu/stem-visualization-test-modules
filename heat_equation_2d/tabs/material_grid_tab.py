"""Material & Grid tab: material, diffusivity, grid, edges and limit comparisons."""

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Select, Slider
from bokeh.plotting import figure

from engine.heat_solver import dt_max
from engine.model import MATERIALS
from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, section_label, status_div, error

TAB = {"title": "Material & Grid", "order": 4}


def _limit_source(engine):
    """dt_max per material as 1-D lists over the grid range (plain floats)."""
    grid = np.arange(11, 62)
    data = {"grid_n": [int(n) for n in grid]}
    for name, alpha in MATERIALS.items():
        data[name] = [float(dt_max(int(n), alpha)) for n in grid]
    return data


def material_grid_tab_layout(engine, storage):
    """Build the material and grid tab; returns (layout, actions)."""
    status = status_div()
    material = Select(title="Material", value=engine.material,
                      options=list(MATERIALS.keys()))
    diff = Slider(start=-7, end=-3.7, value=np.log10(engine.alpha), step=0.01,
                  title="Diffusivity alpha (m^2/s, log10)")
    grid = Slider(start=11, end=61, value=engine.N, step=1, title="Grid nodes per side")
    boundary = Select(title="Edges", value=engine.boundary,
                      options=["fixed_cold", "insulated"])
    apply_btn = Button(label="Apply settings", button_type="success")

    limit_src = ColumnDataSource(_limit_source(engine))
    fig = figure(sizing_mode="stretch_width", height=MAIN_HEIGHT, title="dt_max against grid",
                 x_axis_label="grid nodes per side", y_axis_label="dt_max (s)",
                 y_axis_type="log")
    for name, color in (("copper", "#b87333"), ("steel", "#708090"), ("glass", "#2e8b57")):
        fig.line(x="grid_n", y=name, source=limit_src, color=color, legend_label=name)

    heat_src = ColumnDataSource({"time": [0.0], "fixed_cold": [0.0], "insulated": [0.0]})
    fig_h = figure(sizing_mode="stretch_width", height=DIAGNOSTIC_HEIGHT, title="Total heat per step",
                   x_axis_label="step", y_axis_label="total heat (relative)")
    fig_h.line(x="time", y="fixed_cold", source=heat_src, color="#1f77b4", legend_label="fixed cold")
    fig_h.line(x="time", y="insulated", source=heat_src, color="#d62728", legend_label="insulated")

    def _heat_data(engine):
        steps = 200
        fixed = engine.heat_series("fixed_cold", steps)
        insul = engine.heat_series("insulated", steps)
        return {"time": [int(s) for s, _ in fixed],
                "fixed_cold": [float(v) for _, v in fixed],
                "insulated": [float(v) for _, v in insul]}

    def _sync_diffusivity():
        engine.set_material(material.value)
        diff.value = float(np.log10(engine.alpha))

    def on_material(attr, old, new):
        try:
            _sync_diffusivity()
            limit_src.data = _limit_source(engine)
            status.text = f"Material set to {new}."
        except ValueError as exc:
            status.text = error(str(exc))

    def do_apply():
        try:
            alpha = float(10 ** diff.value)
            engine.setup(N=int(grid.value), alpha=alpha, boundary=boundary.value)
            engine.check()
            limit_src.data = _limit_source(engine)
            heat_src.data = _heat_data(engine)
            status.text = f"Applied: dt_max = {engine.dt_max():.3e} s."
        except ValueError as exc:
            status.text = error(str(exc))

    def refresh():
        limit_src.data = _limit_source(engine)
        heat_src.data = _heat_data(engine)

    material.on_change("value", on_material)
    apply_btn.on_click(do_apply)

    # Fill the heat curve on open so the diagnostic is not empty.
    heat_src.data = _heat_data(engine)

    layout = row(
        column(section_label("Material and grid"), material, diff, grid, boundary,
               apply_btn, status, width=CONTROL_WIDTH + 20),
        column(fig, section_label("Diagnostic"), fig_h, sizing_mode="stretch_width"),
        sizing_mode="stretch_width")
    actions = {"apply_settings": do_apply, "refresh": refresh}
    return layout, actions
