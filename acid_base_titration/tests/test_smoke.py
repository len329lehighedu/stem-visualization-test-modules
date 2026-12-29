"""Smoke: the full app builds and the five tab titles are present."""
import unittest

from bokeh.io import curdoc

import titration_r


class TestSmoke(unittest.TestCase):
    def test_tc_smoke_app_builds(self):
        """AC9: build_app returns a layout containing the tab titles."""
        curdoc().clear()
        layout = titration_r.build_app()
        titles = {getattr(t, "title", None) for t in layout.select({"type": object})}
        for name in ("Curve", "Setup", "Indicator", "Flask and bars", "Mystery"):
            self.assertIn(name, titles)


if __name__ == "__main__":
    unittest.main()
