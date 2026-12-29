"""Entry point: builds the epidemic module as a Bokeh app."""
from bokeh.io import curdoc

from module_theme import THEME
from module_tabs import build_tabs
from engine import Engine


def build_app():
    """Return the tabs of the module; no module-level state is kept."""
    return build_tabs(Engine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
