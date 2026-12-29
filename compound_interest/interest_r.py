"""Entry point: compound interest and inflation module."""
from bokeh.io import curdoc

from module_theme import THEME
from module_tabs import build_tabs
from engine import Engine


def build_app():
    """Build the tabbed Bokeh layout."""
    return build_tabs(Engine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
