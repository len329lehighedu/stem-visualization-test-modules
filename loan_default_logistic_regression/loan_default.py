"""Entry point for the loan default logistic regression module."""
from bokeh.io import curdoc

from engine import Engine
from module_tabs import build_tabs
from module_theme import THEME


def build_app():
    """Build the Bokeh app with all tabs found in tabs/."""
    return build_tabs(Engine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
