"""Entry point: small-angle pendulum period versus the true period."""
from bokeh.io import curdoc

from engine.pendulum import Engine
from module_tabs import build_tabs
from module_theme import THEME


def build_app():
    """Build the root layout with all tabs found in tabs/*_tab.py."""
    return build_tabs(Engine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
