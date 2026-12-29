"""Spread tab: measured RMS against the square-root law and the doubling table."""

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, DataTable, NumberFormatter, StringFormatter, TableColumn, Toggle
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, COLORS, section_label, status_div, ok
from tabs.simulate_tab import N_STEPS, SEED

TAB = {"title": "Spread", "order": 2}


def spread_tab_layout(engine, storage):
    """Build the spread tab; return (layout, actions)."""
    status = status_div()
    toggle = Toggle(label="Show square-root curve", active=True, width=CONTROL_WIDTH)

    rms_src = ColumnDataSource(data={"t": [], "rms": [], "theory": []})
    plot = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width", title="Spread versus time",
                  x_axis_label="t (steps)", y_axis_label="RMS spread")
    measured = plot.line("t", "rms", source=rms_src, color=COLORS["train"], line_width=2,
                         legend_label="measured RMS")
    theory = plot.line("t", "theory", source=rms_src, color=COLORS["truth"], line_dash="dashed",
                       line_width=2, legend_label="step_size times square root of t")

    table_src = ColumnDataSource(data={"quantity": [], "reference_t": [], "theory_t": [],
                                       "measured_t": [], "ratio_to_4": []})
    columns = [
        TableColumn(field="quantity", title="Quantity", formatter=StringFormatter()),
        TableColumn(field="reference_t", title="Reference t0"),
        TableColumn(field="theory_t", title="Theory t (4 t0)"),
        TableColumn(field="measured_t", title="Measured t"),
        TableColumn(field="ratio_to_4", title="Ratio to 4", formatter=NumberFormatter(format="0.000")),
    ]
    table = DataTable(source=table_src, columns=columns, height=120, sizing_mode="stretch_width")

    def refresh():
        """Read the stored simulation and redraw the RMS curve and table."""
        run = storage.get("simulate")
        if run is None:
            positions = engine.simulate(1000, 1.0, N_STEPS, SEED)
            run = {"positions": positions, "s": 1.0}
            storage["simulate"] = run
        positions = run["positions"]
        s = float(run["s"])
        rms = engine.rms_spread(positions)
        t = np.arange(rms.size)
        theory_curve = engine.theory_rms(t, s)
        rms_src.data = {"t": t.tolist(), "rms": rms.tolist(), "theory": theory_curve.tolist()}
        measured.visible = True
        theory.visible = bool(toggle.active)
        rows = engine.doubling_table(rms, s)
        table_src.data = {k: [r[k] for r in rows] for k in rows[0]}
        status.text = ok(f"Spread recomputed for step size {s}.")

    toggle.on_change("active", lambda attr, old, new: refresh())

    layout = column(
        section_label("Spread"),
        row(toggle, width=CONTROL_WIDTH + 20),
        plot,
        section_label("Time to double the spread"),
        table,
        status,
        sizing_mode="stretch_width",
    )
    return layout, {"refresh": refresh}
