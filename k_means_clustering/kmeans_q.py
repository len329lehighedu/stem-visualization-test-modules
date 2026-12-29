"""Entry point for the K-means clustering module."""
from bokeh.io import curdoc

from module_theme import THEME
from module_tabs import build_tabs
from engine.kmeans import KMeansEngine


def build_app():
    """Build the Bokeh layout with all tabs."""
    return build_tabs(KMeansEngine(), {})


curdoc().theme = THEME
curdoc().add_root(build_app())
