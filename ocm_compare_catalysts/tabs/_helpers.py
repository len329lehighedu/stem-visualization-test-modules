"""Shared Bokeh helpers for tabs."""
from bokeh.models import Div


def status_div(text="", ok=True):
    """Return a status Div; errors are shown in red."""
    colour = "#1b5e20" if ok else "#b71c1c"
    return Div(text=f"<span style='color:{colour}'>{text}</span>", width=420)


def set_status(div, text, ok=True):
    """Replace the message of a status Div."""
    colour = "#1b5e20" if ok else "#b71c1c"
    div.text = f"<span style='color:{colour}'>{text}</span>"
