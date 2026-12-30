"""Entry point: builds the enzyme kinetics Bokeh app."""
from bokeh.io import curdoc

from module_theme import THEME
from module_tabs import build_tabs
from engine import Engine


def build_app():
    """Return the tabs layout for the module."""
    return build_tabs(Engine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
