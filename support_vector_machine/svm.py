"""Entry point: builds the SVM module as a Bokeh app."""
from bokeh.io import curdoc

from module_tabs import build_tabs
from module_theme import THEME
from engine.model import Engine


def build_app():
    """Return the tabbed layout for the module."""
    return build_tabs(Engine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
