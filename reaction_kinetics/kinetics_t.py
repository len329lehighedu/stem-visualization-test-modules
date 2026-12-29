"""Bokeh entry point for the reaction kinetics module."""
from bokeh.io import curdoc

from module_tabs import build_tabs
from module_theme import THEME
from engine.kinetics import Engine


def build_app():
    """Build the tabbed application with a fresh engine and empty storage."""
    return build_tabs(Engine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
