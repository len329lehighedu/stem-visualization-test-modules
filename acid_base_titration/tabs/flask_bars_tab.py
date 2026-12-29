"""Flask and bars tab: solution colour and burette level, plus HA and A- amounts."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Div, Select, Slider
from bokeh.plotting import figure

from engine import indicator as ind
from engine.check_datafile import validate_params
from engine.curve import interpolate_at
from tabs._common import read_params, set_status, status_div

TAB = {"title": "Flask and bars", "order": 4}

BAR_COLORS = ["#2f6fbf", "#c62828"]
FLASK_BOTTOM, FLASK_TOP = 0.0, 1.0
FLASK_HALF_WIDTH = 0.35
BURETTE_X = 1.35
BURETTE_HALF_WIDTH = 0.06


def _flask_geometry(level_frac):
    """Vertices of the solution region, a rectangle filled to level_frac of the flask height."""
    top = FLASK_BOTTOM + (FLASK_TOP - FLASK_BOTTOM) * max(min(level_frac, 1.0), 0.0)
    return {"left": [-FLASK_HALF_WIDTH], "right": [FLASK_HALF_WIDTH],
            "bottom": [FLASK_BOTTOM], "top": [top]}


def flask_bars_tab_layout(engine, storage):
    """Return (layout, actions). 'refresh' redraws flask, burette and HA/A- bars.

    For a base analyte the 'HA' bar is the acid form BH+ and 'A-' the base form.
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
    indicator = Select(title="Indicator shown in the flask", value="phenolphthalein",
                       options=ind.INDICATOR_NAMES)

    flask_src = ColumnDataSource(data=_flask_geometry(0.0) | {"colour": ["#e8f0ff"]})
    burette_src = ColumnDataSource(data={"left": [BURETTE_X - BURETTE_HALF_WIDTH],
                                         "right": [BURETTE_X + BURETTE_HALF_WIDTH],
                                         "bottom": [0.0], "top": [1.0]})
    burette_level_src = ColumnDataSource(data={"x": [BURETTE_X], "y": [1.0]})
    bar_src = ColumnDataSource(data={"species": ["HA", "A-"], "moles": [0.0, 0.0],
                                     "color": BAR_COLORS})

    flask_fig = figure(height=360, width=340, title="Flask and burette",
                       x_range=(-0.6, 1.6), y_range=(-0.02, 1.08), tools="",
                       x_axis_label="", y_axis_label="Level (fraction of full flask)")
    flask_fig.xgrid.visible = False
    flask_fig.ygrid.visible = False
    flask_fig.xaxis.visible = False
    flask_fig.quad(left="left", right="right", bottom="bottom", top="top",
                   source=flask_src, fill_color="colour", fill_alpha=0.9, line_color="#2c3e50")
    flask_fig.quad(left="left", right="right", bottom="bottom", top="top",
                   source=burette_src, fill_color="#2f6fbf", fill_alpha=0.25,
                   line_color="#2f6fbf")
    flask_fig.scatter("x", "y", source=burette_level_src, size=10, color="#2f6fbf",
                      marker="dash")
    flask_fig.text(x=[BURETTE_X], y=[1.04], text=["burette"], text_align="center",
                   text_font_size="11px")
    flask_fig.text(x=[0.0], y=[1.04], text=["flask"], text_align="center",
                   text_font_size="11px")

    bar_fig = figure(height=360, sizing_mode="stretch_width", title="HA and A- amounts",
                     x_range=["HA", "A-"], y_axis_label="moles", tools="pan,reset,save")
    bar_fig.vbar(x="species", top="moles", width=0.5, color="color", source=bar_src)
    stats = Div(text="", width=420)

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
        full_ml = 2.5 * curve["V_eq"]
        added.end = max(full_ml, 0.01)
        v = float(np.clip(added.value, 0.0, added.end))
        at = interpolate_at(curve, v)
        # Liquid level rises with the added volume; the flask holds V_a + full titrant.
        level = min((params["analyte_volume_ml"] + v)
                    / (params["analyte_volume_ml"] + full_ml), 1.0)
        colour = ind.flask_colour(at["pH"], indicator.value)
        hex_colour = "#%02x%02x%02x" % tuple(int(round(255 * float(c))) for c in colour)
        flask_src.data = _flask_geometry(level) | {"colour": [hex_colour]}
        burette_level = 1.0 - v / max(full_ml, 1e-9)
        burette_src.data = {"left": [BURETTE_X - BURETTE_HALF_WIDTH],
                            "right": [BURETTE_X + BURETTE_HALF_WIDTH],
                            "bottom": [0.0], "top": [float(burette_level)]}
        burette_level_src.data = {"x": [BURETTE_X], "y": [float(burette_level)]}
        bar_src.data = {"species": ["HA", "A-"],
                        "moles": [float(at["HA_moles"]), float(at["A_moles"])],
                        "color": BAR_COLORS}
        stats.text = ("<b>pH now</b> %.2f. The buffer region is where HA and A- are both "
                      "large; the jump comes when HA is nearly used up." % at["pH"])

    for w in (analyte_kind, acid_type, pka, analyte_conc, titrant_conc, analyte_volume,
              added, indicator):
        w.on_change("value", lambda attr, old, new: refresh())

    controls = column(analyte_kind, acid_type, pka, analyte_conc, titrant_conc,
                      analyte_volume, added, indicator, stats, status, width=440)
    layout = row(controls, row(flask_fig, bar_fig, sizing_mode="stretch_width"),
                 sizing_mode="stretch_width")
    actions = {"refresh": refresh}
    refresh()
    return layout, actions
