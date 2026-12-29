"""Entry point for the epidemic outbreak module."""
from bokeh.io import curdoc

from engine import Engine
from module_tabs import build_tabs
from module_theme import THEME


def build_app():
    """Return the root layout with all tabs built from tabs/*_tab.py."""
    return build_tabs(Engine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
