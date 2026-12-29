"""Entry point for the k-nearest neighbours module."""
from bokeh.io import curdoc

from engine.model import Engine
from module_tabs import build_tabs
from module_theme import THEME


def build_app():
    """Build the tabbed application around a fresh engine."""
    return build_tabs(Engine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
