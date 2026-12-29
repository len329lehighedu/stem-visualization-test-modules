"""Entry point: builds the sorting comparison app with its two tabs."""

from bokeh.io import curdoc

from module_theme import THEME
from module_tabs import build_tabs
from engine.experiment import Engine


def build_app():
    """Return the root layout with all tabs; holds no module-level state."""
    return build_tabs(Engine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
