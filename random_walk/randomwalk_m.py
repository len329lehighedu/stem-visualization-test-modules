"""Entry point for the random walk to diffusion module."""

from bokeh.io import curdoc

from module_tabs import build_tabs
from module_theme import THEME
from engine.model import Engine


def build_app():
    """Build the tabbed application with a fresh engine."""
    return build_tabs(Engine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
