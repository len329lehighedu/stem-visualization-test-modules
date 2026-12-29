"""Entry point: builds the SINDy learning app with one Engine and storage per session."""
from bokeh.io import curdoc
from bokeh.models import Tabs, TabPanel

from module_theme import THEME
from engine.model import Engine
from tabs.train_tab import train_tab_layout
from tabs.ensemble_tab import ensemble_tab_layout
from tabs.test_tab import test_tab_layout
from tabs.predict_tab import predict_tab_layout
from tabs.nn_compare_tab import nn_compare_tab_layout


def build_app():
    """Create a fresh engine and storage for one Bokeh session and return the tabs."""
    engine = Engine()
    storage = {"runs": {}, "order": [], "upload": None}
    train_layout, _train_actions = train_tab_layout(engine, storage)
    ensemble_layout, ensemble_actions = ensemble_tab_layout(engine, storage)
    test_layout, test_actions = test_tab_layout(engine, storage)
    predict_layout, predict_actions = predict_tab_layout(engine, storage)
    nn_layout, nn_actions = nn_compare_tab_layout(engine, storage)
    tabs = Tabs(tabs=[
        TabPanel(child=train_layout, title="Train & Validate"),
        TabPanel(child=ensemble_layout, title="E-SINDy"),
        TabPanel(child=test_layout, title="Test"),
        TabPanel(child=predict_layout, title="Predict"),
        TabPanel(child=nn_layout, title="NN vs SINDy"),
    ], sizing_mode="stretch_width")

    def on_active(attr, old, new):
        if new == 1:
            ensemble_actions["refresh"]()
        elif new == 2:
            test_actions["refresh"]()
        elif new == 3:
            predict_actions["refresh"]()
        elif new == 4:
            nn_actions["refresh"]()

    tabs.on_change("active", on_active)
    return tabs


curdoc().theme = THEME
curdoc().add_root(build_app())
