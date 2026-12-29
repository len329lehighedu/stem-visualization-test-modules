"""Entry point: builds the Network_X Bokeh app from the design kit tabs."""
from bokeh.io import curdoc

from module_tabs import build_tabs
from module_theme import THEME
from engine import Engine


def build_app():
    """Return the root layout with every tab found in tabs/."""
    return build_tabs(Engine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
