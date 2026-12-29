"""Entry point for the PCA module.

Run with: python3 pca_x.py (served through flask_app.py by the platform).
"""
from bokeh.io import curdoc

from module_theme import THEME
from module_tabs import build_tabs
from engine.model import Engine


def build_app():
    """Build the tabs for one session; every session gets its own Engine and storage."""
    return build_tabs(Engine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
