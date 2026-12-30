"""Entry point: builds the Q-learning grid world Bokeh app."""
from bokeh.io import curdoc

from engine.qlearn import Engine
from module_tabs import build_tabs
from module_theme import THEME


def build_app():
    """Return the root layout with one tab per tabs/*_tab.py file."""
    return build_tabs(Engine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
