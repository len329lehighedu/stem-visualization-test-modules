"""Entry point: builds the Le Chatelier equilibrium Bokeh app."""

from bokeh.io import curdoc

from engine.engine import Engine
from module_tabs import build_tabs
from module_theme import THEME


def build_app():
    """Return the root layout with every tab found in tabs/."""
    return build_tabs(Engine(), {})


if __name__.startswith("bokeh_app") or __name__ == "__main__":
    curdoc().theme = THEME
    curdoc().add_root(build_app())
