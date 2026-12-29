"""Entry point for the gradient descent module."""
from bokeh.io import curdoc

from module_theme import THEME
from module_tabs import build_tabs
from engine.descent import Engine


def build_app():
    """Return the Bokeh layout with every tab found in tabs/."""
    return build_tabs(Engine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
