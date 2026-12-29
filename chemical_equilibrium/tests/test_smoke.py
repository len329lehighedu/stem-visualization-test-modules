"""Smoke test: the whole app builds and shows the expected tab titles."""
import unittest

from bokeh.io import curdoc

import equilibrium_x


class TestSmoke(unittest.TestCase):
    """SM1: the app builds without exception and lists all three tabs."""

    def test_tc_sm_01_app_builds(self):
        """SM1 (AC8): build_app returns a layout with the expected tab titles."""
        curdoc().clear()
        app = equilibrium_x.build_app()
        titles = {panel.title for panel in app.select({"type": __import__("bokeh.models", fromlist=["TabPanel"]).TabPanel})}
        for expected in ("Disturb", "Compare reactions", "Tricky cases"):
            self.assertIn(expected, titles)


if __name__ == "__main__":
    unittest.main()
