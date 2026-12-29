"""Entry point for the waves module: builds the Bokeh app from the tab files."""

from bokeh.io import curdoc

from module_theme import THEME
from module_tabs import build_tabs

from engine.wave import Engine


def build_app():
    """Return the root layout with one tab per tabs/*_tab.py file."""
    return build_tabs(Engine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
