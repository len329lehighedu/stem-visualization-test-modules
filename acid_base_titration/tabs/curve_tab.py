"""Curve tab: drag the added volume and read the pH curve, markers and prediction."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Div, Select, Slider, TextInput
from bokeh.plotting import figure

from engine.check_datafile import validate_params
from tabs._common import (CURVE_DARK, EQ_RED, HALF_GREEN, TITRANT_BLUE,
                          params_ok, read_params, set_status, status_div)

TAB = {"title": "Curve", "order": 1}


def _flat(values):
    """1-D list of floats for a ColumnDataSource column."""
    return [float(x) for x in np.ravel(np.asarray(values, dtype=float))]


def curve_tab_layout(engine, storage):
    """Return (layout, actions) for the Curve tab.

    actions: 'refresh' redraws the curve; 'reveal' compares the learner's
    predicted equivalence pH with the computed value. The typed prediction is
    mirrored into storage["predict_ph"] so the reveal reads it from the run state.
    """
    status = status_div()
    analyte_kind = Select(title="Analyte", value="acid", options=["acid", "base"])
    acid_type = Select(title="Strength", value="weak", options=["strong", "weak"])
    pka = Slider(title="pKa of the weak analyte", start=2.0, end=12.0, step=0.05, value=4.75)
    analyte_conc = Slider(title="Analyte concentration (mol/L)", start=0.001, end=1.0,
                          step=0.001, value=0.1)
    titrant_conc = Slider(title="Titrant concentration (mol/L)", start=0.001, end=1.0,
                          step=0.001, value=0.1)
    analyte_volume = Slider(title="Analyte volume (mL)", start=10.0, end=100.0, step=1.0,
                            value=25.0)
    added = Slider(title="Added titrant (mL)", start=0.0, end=1.0, step=0.01, value=0.0)
    predict = TextInput(title="Your predicted equivalence pH", value="")
    reveal_btn = Button(label="Reveal prediction", button_type="primary")
    reveal_text = Div(text="", width=420)

    curve_src = ColumnDataSource(data={"x": [], "y": []})
    dpH_src = ColumnDataSource(data={"x": [], "y": []})
    eq_src = ColumnDataSource(data={"x": [], "y": []})
    half_src = ColumnDataSource(data={"x": [], "y": []})
    cur_src = ColumnDataSource(data={"x": [], "y": []})

    fig = figure(height=420, sizing_mode="stretch_width", title="pH curve",
                 x_axis_label="Added titrant (mL)", y_axis_label="pH",
                 tools="pan,wheel_zoom,reset,save")
    fig.line("x", "y", source=curve_src, line_width=3, color=CURVE_DARK, legend_label="curve")
    fig.scatter("x", "y", source=eq_src, size=12, color=EQ_RED, legend_label="equivalence")
    fig.scatter("x", "y", source=half_src, size=10, color=HALF_GREEN,
                marker="diamond", legend_label="half-equivalence")
    fig.scatter("x", "y", source=cur_src, size=9, color=TITRANT_BLUE, legend_label="current volume")
    fig.legend.location = "bottom_right"

    dpH_fig = figure(height=260, sizing_mode="stretch_width", title="Steepness dpH/dV",
                     x_axis_label="Added titrant (mL)", y_axis_label="dpH/dV",
                     tools="pan,reset")
    dpH_fig.line("x", "y", source=dpH_src, line_width=2, color=TITRANT_BLUE)

    readout = Div(text="", width=420)

    def _params():
        return read_params({"analyte_kind": analyte_kind.value,
                            "acid_type": acid_type.value, "pka": pka.value,
                            "analyte_conc": analyte_conc.value,
                            "titrant_conc": titrant_conc.value,
                            "analyte_volume_ml": analyte_volume.value})

    def _sync_ranges(curve):
        added.end = max(curve["V_eq"] * 2.5, 0.01)
        added.value = min(added.value, added.end)
        fig.x_range.start = 0.0
        fig.x_range.end = float(curve["volume"][-1])
        dpH_fig.x_range.start = 0.0
        dpH_fig.x_range.end = float(curve["volume"][-1])

    def refresh():
        params = _params()
        errors = validate_params(params)
        set_status(status, errors)
        if errors:
            return
        pka.disabled = acid_type.value != "weak"
        curve = engine.curve(params)
        _sync_ranges(curve)
        v = _flat(curve["volume"])
        ph = _flat(curve["pH"])
        curve_src.data = {"x": v, "y": ph}
        dpH_src.data = {"x": v, "y": _flat(np.gradient(np.asarray(ph), np.asarray(v)))}
        eq_src.data = {"x": [float(curve["V_eq"])], "y": [float(curve["pH_eq"])]}
        half_src.data = {"x": [float(curve["V_half"])], "y": [float(curve["pH_half"])]}
        pt = engine.ph_at_volume(params, added.value)
        cur_src.data = {"x": [float(added.value)], "y": [float(pt)]}
        readout.text = ("<b>Starting pH</b> %.2f &nbsp; <b>pH now</b> %.2f &nbsp; "
                        "<b>V<sub>eq</sub></b> %.2f mL" % (ph[0], pt, curve["V_eq"]))
        for w in curve["warnings"]:
            readout.text += "<br>&#9888; %s" % w

    def reveal_prediction():
        params = _params()
        if not params_ok(params):
            reveal_text.text = "Fix the inputs above before revealing."
            return
        try:
            guess = float(str(storage.get("predict_ph", "")).strip())
        except ValueError:
            reveal_text.text = "Type a numeric pH guess first."
            return
        curve = engine.curve(params)
        pH_eq = curve["pH_eq"]
        msg = ("Computed equivalence pH: <b>%.2f</b>. Your guess was off by %.2f. "
               % (pH_eq, guess - pH_eq))
        if analyte_kind.value == "acid" and acid_type.value == "weak":
            msg += "A weak acid's salt is basic, so the equivalence pH is above 7."
        elif analyte_kind.value == "base" and acid_type.value == "weak":
            msg += "A weak base's salt is acidic, so the equivalence pH is below 7."
        else:
            msg += "Strong acid with strong base gives pH 7 only with strong partners."
        msg += " Equivalence does not always mean pH 7."
        reveal_text.text = msg
        storage["reveal_text"] = msg

    for w in (analyte_kind, acid_type, pka, analyte_conc, titrant_conc, analyte_volume):
        w.on_change("value", lambda attr, old, new: refresh())
    added.on_change("value", lambda attr, old, new: refresh())
    predict.on_change("value", lambda attr, old, new: storage.__setitem__("predict_ph", new))
    reveal_btn.on_click(reveal_prediction)

    main_col = column(fig, row(readout, sizing_mode="stretch_width"), sizing_mode="stretch_width")
    controls = column(analyte_kind, acid_type, pka, analyte_conc, titrant_conc,
                      analyte_volume, added, predict, reveal_btn, reveal_text, status,
                      width=440)
    dph_col = column(dpH_fig, sizing_mode="stretch_width")
    layout = row(controls, column(main_col, dph_col, sizing_mode="stretch_width"),
                 sizing_mode="stretch_width")
    actions = {"refresh": refresh, "reveal": reveal_prediction}
    refresh()
    return layout, actions
