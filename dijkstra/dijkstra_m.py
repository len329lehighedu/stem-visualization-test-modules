"""Entry point for the Dijkstra shortest path walkthrough module."""

from bokeh.io import curdoc

from module_tabs import build_tabs
from module_theme import THEME


def build_app():
    """Build the tabbed Bokeh application for one session.

    The tabs create engine.session_state.State through their storage, so no
    engine facade is passed in (the old facade module was removed).
    """
    return build_tabs(None, {})


curdoc().theme = THEME
curdoc().add_root(build_app())
