"""Indicator tab: colour change band, endpoint and equivalence on the curve."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Div, Select, Slider
from bokeh.plotting import figure

from engine import indicator as ind
from tabs._common import CURVE_DARK, EQ_RED, TITRANT_BLUE, read_params, set_status, status_div
from engine.check_datafile import validate_params

TAB = {"title": "Indicator", "order": 3}


def _flat(values):
    """1-D list of floats for a ColumnDataSource column."""
    return [float(x) for x in np.ravel(np.asarray(values, dtype=float))]


def indicator_tab_layout(engine, storage):
    """Return (layout, actions). 'refresh' redraws curve, band and endpoint."""
    status = status_div()
    indicator = Select(title="Indicator", value="phenolphthalein",
                       options=ind.INDICATOR_NAMES)
    added = Slider(title="Added titrant (mL)", start=0.0, end=1.0, step=0.01, value=0.0)
    analyte_kind = Select(title="Analyte", value="acid", options=["acid", "base"])
    acid_type = Select(title="Strength", value="strong", options=["strong", "weak"])
    pka = Slider(title="pKa of the weak analyte", start=2.0, end=12.0, step=0.05, value=4.75)
    analyte_conc = Slider(title="Analyte concentration (mol/L)", start=0.001, end=1.0,
                          step=0.001, value=0.1)
    titrant_conc = Slider(title="Titrant concentration (mol/L)", start=0.001, end=1.0,
                          step=0.001, value=0.1)
    analyte_volume = Slider(title="Analyte volume (mL)", start=10.0, end=100.0, step=1.0,
                            value=25.0)
    explain = Div(text="", width=420)

    curve_src = ColumnDataSource(data={"x": [], "y": []})
    band_src = ColumnDataSource(data={"x": [], "top": [], "bottom": []})
    end_src = ColumnDataSource(data={"x": [], "y": []})
    eq_src = ColumnDataSource(data={"x": [], "y": []})

    fig = figure(height=440, sizing_mode="stretch_width", title="Indicator on the curve",
                 x_axis_label="Added titrant (mL)", y_axis_label="pH",
                 tools="pan,wheel_zoom,reset,save")
    fig.line("x", "y", source=curve_src, line_width=3, color=CURVE_DARK, legend_label="curve")
    fig.varea(x="x", y1="bottom", y2="top", source=band_src, fill_alpha=0.25,
              color=TITRANT_BLUE, legend_label="indicator transition band")
    fig.scatter("x", "y", source=end_src, size=11, color=TITRANT_BLUE, marker="triangle",
                legend_label="endpoint")
    fig.scatter("x", "y", source=eq_src, size=11, color=EQ_RED, legend_label="equivalence")
    fig.legend.location = "bottom_right"

    def _params():
        return read_params({"analyte_kind": analyte_kind.value,
                            "acid_type": acid_type.value, "pka": pka.value,
                            "analyte_conc": analyte_conc.value,
                            "titrant_conc": titrant_conc.value,
                            "analyte_volume_ml": analyte_volume.value})

    def refresh():
        params = _params()
        errors = validate_params(params)
        set_status(status, errors)
        if errors:
            return
        curve = engine.curve(params)
        added.end = max(curve["V_eq"] * 2.5, 0.01)
        fig.x_range.start = 0.0
        fig.x_range.end = float(curve["volume"][-1])
        v = _flat(curve["volume"])
        curve_src.data = {"x": v, "y": _flat(curve["pH"])}
        band = ind.transition_band(indicator.value)
        if band is None:
            band_src.data = {"x": [], "top": [], "bottom": []}
        else:
            lo, hi = band
            band_src.data = {"x": v,
                             "bottom": [float(lo)] * len(v),
                             "top": [float(hi)] * len(v)}
        res = ind.endpoint_and_band(curve, indicator.value)
        storage["endpoint_volume"] = res["endpoint"]
        if res["endpoint"] is None:
            end_src.data = {"x": [], "y": []}
        else:
            pka_in = ind.INDICATORS[indicator.value]["pka"]
            end_src.data = {"x": [float(res["endpoint"])], "y": [float(pka_in)]}
        eq_src.data = {"x": [float(curve["V_eq"])], "y": [float(curve["pH_eq"])]}
        explain.text = ("<b>Endpoint</b> is where the indicator is 50 %% converted; "
                        "<b>equivalence</b> is where the moles are equal. "
                        "%s") % (res["message"] or "The indicator range matches the jump.")

    for w in (indicator, analyte_kind, acid_type, pka, analyte_conc, titrant_conc,
              analyte_volume, added):
        w.on_change("value", lambda attr, old, new: refresh())

    controls = column(indicator, added, analyte_kind, acid_type, pka, analyte_conc,
                      titrant_conc, analyte_volume, explain, status, width=440)
    layout = row(controls, column(fig, sizing_mode="stretch_width"),
                 sizing_mode="stretch_width")
    actions = {"refresh": refresh}
    refresh()
    return layout, actions
