"""Entry point for the finite square well module."""

from bokeh.io import curdoc

from engine.well import Engine
from module_tabs import build_tabs
from module_theme import THEME


def build_app():
    """Build the tabbed Bokeh application with a fresh engine and empty storage."""
    return build_tabs(Engine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
