"""Entry point for the 3x3 image convolution explorer."""

from bokeh.io import curdoc

from module_theme import THEME
from module_tabs import build_tabs

from engine.convolution import Engine

TAB_ORDER = ["filter", "worked_sum", "edges_scaling"]


def build_app():
    """Build the tabbed application with a fresh engine and empty storage."""
    return build_tabs(Engine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
