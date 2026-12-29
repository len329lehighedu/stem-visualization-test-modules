"""Smoke test: build_app returns Tabs with five tabs (Train, E-SINDy, Test, Predict, NN vs SINDy)."""
import unittest

from bokeh.models import Tabs

import SINDy_rebuild


class TestSmoke(unittest.TestCase):
    def test_build_app_returns_four_tabs(self):
        """AC1: build_app returns five tabs; the four original titles are unchanged, the fifth is the new tab."""
        app = SINDy_rebuild.build_app()
        self.assertIsInstance(app, Tabs)
        self.assertEqual(len(app.tabs), 5)
        titles = [p.title for p in app.tabs]
        self.assertEqual(titles[:4], ["Train & Validate", "E-SINDy", "Test", "Predict"])
        self.assertEqual(titles[4], "NN vs SINDy")


if __name__ == "__main__":
    unittest.main()
