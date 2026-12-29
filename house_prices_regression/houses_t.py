"""Entry point for the ridge and lasso house-price module."""

from bokeh.io import curdoc

from module_tabs import build_tabs
from module_theme import THEME
from engine import Engine


def build_app():
    """Build the root layout with all tabs.

    The engine is created per call; no module-level mutable state is kept.
    """
    return build_tabs(Engine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
