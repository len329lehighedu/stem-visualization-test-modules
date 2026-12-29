"""Entry point for the 2D heat equation module."""

from bokeh.io import curdoc

from engine.model import Engine
from module_tabs import build_tabs
from module_theme import THEME


def build_app():
    """Build the tabbed Bokeh layout for this module."""
    return build_tabs(Engine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
