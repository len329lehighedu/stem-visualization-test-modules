"""Entry point: decision tree vs random forest on two interleaved moons."""
from bokeh.io import curdoc

from engine.model import Engine
from module_tabs import build_tabs
from module_theme import THEME


def build_app():
    """Build the tabbed application. Holds no module-level mutable state."""
    return build_tabs(Engine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
