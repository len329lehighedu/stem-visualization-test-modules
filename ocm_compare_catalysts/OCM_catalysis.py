"""Entry point: builds the OCM catalysis Bokeh app with four tabs."""
from bokeh.io import curdoc
from bokeh.models import Tabs, TabPanel

from module_theme import THEME
from engine.data_io import load_dataset
from tabs.explore_tab import explore_tab_layout
from tabs.regression_tab import regression_tab_layout
from tabs.classification_tab import classification_tab_layout
from tabs.predict_tab import predict_tab_layout
from app_paths import DATA_FILE

_FRAME_CACHE = {}


def _shared_frame():
    """Load and clean the CSV once per process; the frame is read-only."""
    if "frame" not in _FRAME_CACHE:
        frame, dropped = load_dataset(DATA_FILE)
        _FRAME_CACHE["frame"] = frame
        _FRAME_CACHE["dropped"] = dropped
    return _FRAME_CACHE["frame"], _FRAME_CACHE["dropped"]


def build_app():
    """Create per-session storage and the four tabs."""
    frame, dropped = _shared_frame()
    storage = {"latest_regression": None, "latest_classifier": None}
    explore_layout, _ = explore_tab_layout(frame, storage)
    regression_layout, _ = regression_tab_layout(frame, storage)
    classification_layout, _ = classification_tab_layout(frame, storage)
    predict_layout, _ = predict_tab_layout(frame, storage)
    return Tabs(tabs=[
        TabPanel(child=explore_layout, title="Explore"),
        TabPanel(child=regression_layout, title="Regression"),
        TabPanel(child=classification_layout, title="Classification"),
        TabPanel(child=predict_layout, title="Predict"),
    ])


curdoc().theme = THEME
curdoc().add_root(build_app())
