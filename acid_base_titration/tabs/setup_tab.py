"""Setup tab: overlay saved scenarios to compare strength, concentration and pKa."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import (Button, ColumnDataSource, DataTable, Div, Select,
                          Slider, TableColumn)
from bokeh.plotting import figure

from tabs._common import status_div, set_status, read_params
from engine.check_datafile import validate_params
from engine.engine import OVERLAY_LIMIT

TAB = {"title": "Setup", "order": 2}

PALETTE = ["#2f6fbf", "#c62828", "#2e7d32", "#6a1b9a", "#ef6c00"]


def _flat(values):
    """1-D list of floats for a ColumnDataSource column."""
    return [float(x) for x in np.ravel(np.asarray(values, dtype=float))]


def setup_tab_layout(engine, storage):
    """Return (layout, actions). 'add' stores the current scenario; 'refresh' redraws."""
    status = status_div()
    titrant_strength = Select(title="Titrant", value="strong", options=["strong"])
    analyte_conc_setup = Slider(title="Analyte concentration (mol/L)", start=0.001,
                                end=1.0, step=0.001, value=0.1)
    pka_setup = Slider(title="pKa of the weak analyte", start=2.0, end=12.0,
                       step=0.05, value=4.75)
    run_overlay = Button(label="Add scenario", button_type="primary")
    kind = Select(title="Analyte", value="acid", options=["acid", "base"])
    strength = Select(title="Analyte strength", value="weak", options=["strong", "weak"])
    volume = Slider(title="Analyte volume (mL)", start=10.0, end=100.0, step=1.0, value=25.0)

    table_src = ColumnDataSource(data={"scenario": [], "description": []})
    table = DataTable(source=table_src, columns=[
        TableColumn(field="scenario", title="Scenario"),
        TableColumn(field="description", title="Description")],
        height=180, sizing_mode="stretch_width")

    fig = figure(height=460, sizing_mode="stretch_width", title="Saved scenarios",
                 x_axis_label="Added titrant (mL)", y_axis_label="pH",
                 tools="pan,wheel_zoom,reset,save")
    series = []
    for i in range(OVERLAY_LIMIT):
        src = ColumnDataSource(data={"x": [], "y": []})
        series.append(src)
        fig.line("x", "y", source=src, line_width=2, color=PALETTE[i],
                 legend_label="scenario %d" % (i + 1))
    fig.legend.location = "bottom_right"

    def _params():
        return read_params({"analyte_kind": kind.value, "acid_type": strength.value,
                            "pka": pka_setup.value, "analyte_conc": analyte_conc_setup.value,
                            "titrant_conc": 0.1, "analyte_volume_ml": volume.value})

    def refresh():
        saved = engine.overlay_list(storage)
        table_src.data = {
            "scenario": ["scenario %d" % (i + 1) for i in range(len(saved))],
            "description": ["%s %s, C=%.3g, pKa=%.2f" % (
                p["acid_type"], p["analyte_kind"], p["analyte_conc"], p["pka"]) for p in saved],
        }
        for i, src in enumerate(series):
            if i < len(saved):
                curve = engine.curve(saved[i])
                src.data = {"x": _flat(curve["volume"]), "y": _flat(curve["pH"])}
            else:
                src.data = {"x": [], "y": []}

    def add():
        params = _params()
        errors = validate_params(params)
        set_status(status, errors)
        if errors:
            return
        try:
            engine.overlay_add(storage, params)
        except ValueError as exc:
            set_status(status, [str(exc)])
            return
        refresh()

    run_overlay.on_click(add)
    for w in (titrant_strength, analyte_conc_setup, pka_setup, kind, strength, volume):
        w.on_change("value", lambda attr, old, new: refresh())

    controls = column(kind, strength, volume, titrant_strength, analyte_conc_setup,
                      pka_setup, run_overlay, status, width=440)
    layout = row(controls, column(fig, table, sizing_mode="stretch_width"),
                 sizing_mode="stretch_width")
    actions = {"add": add, "refresh": refresh}
    refresh()
    return layout, actions
