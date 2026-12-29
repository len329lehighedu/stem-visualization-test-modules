"""Entry point for the acid-base titration module.

Run with: python3 titration_r.py (through flask_app.py in the platform).
"""
from bokeh.io import curdoc

from engine.engine import Engine
from module_tabs import build_tabs
from module_theme import THEME


def build_app():
    """Return the Bokeh layout containing every tab."""
    return build_tabs(Engine(), {})


if __name__.startswith("bokeh_app") or __name__ == "__main__":
    curdoc().theme = THEME
    curdoc().add_root(build_app())
