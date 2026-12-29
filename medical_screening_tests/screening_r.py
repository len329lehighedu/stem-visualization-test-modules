"""Entry point for the screening-test module.

Builds the Bokeh application from the four tabs found in tabs/.
"""

from bokeh.io import curdoc

from engine.screening import Engine
from module_tabs import build_tabs
from module_theme import THEME


def build_app():
    """Return the root layout of the module with all tabs."""
    return build_tabs(Engine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
