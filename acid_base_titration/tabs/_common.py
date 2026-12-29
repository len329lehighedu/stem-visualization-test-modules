"""Shared helpers for the tabs: status line, colours and the analyte controls."""
from bokeh.models import Div

from engine.check_datafile import validate_params

TITRANT_BLUE = "#2f6fbf"
CURVE_DARK = "#1d2633"
EQ_RED = "#c62828"
HALF_GREEN = "#2e7d32"
CURRENT_GREY = "#777777"


def status_div():
    """A Div used to show errors and messages to the learner."""
    return Div(text="", width=420, styles={"color": "#8a1c1c"})


def set_status(div, errors):
    """Show validation messages, or clear the status line."""
    div.text = "<br>".join(errors) if errors else ""


def read_params(values):
    """Build a params dict from widget values; numeric fields coerced."""
    return {
        "analyte_kind": values["analyte_kind"],
        "acid_type": values["acid_type"],
        "pka": float(values["pka"]),
        "analyte_conc": float(values["analyte_conc"]),
        "titrant_conc": float(values["titrant_conc"]),
        "analyte_volume_ml": float(values["analyte_volume_ml"]),
    }


def params_ok(params):
    """True when the parameter dict passes validation."""
    return not validate_params(params)
