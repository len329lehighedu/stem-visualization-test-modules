"""Entry point for the Gaussian process rate module."""
from bokeh.io import curdoc

from module_tabs import build_tabs
from module_theme import THEME
from engine.gp_engine import Engine


def build_app():
    """Build the Bokeh layout with one tab per tabs/*_tab.py file."""
    return build_tabs(Engine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
