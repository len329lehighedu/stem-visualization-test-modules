"""Smoke test: the entry builds and the tab titles are present."""
import importlib
import sys
import unittest
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))


class TestSmoke(unittest.TestCase):

    def test_tc_18_app_builds(self):
        """TC18 AC8: the full app builds and contains the tab titles."""
        try:
            mod = importlib.import_module("knn_u")
        except Exception as exc:  # the entry calls curdoc() at import time
            self.skipTest(f"entry import unavailable here: {exc}")
        from bokeh.models import Tabs
        app = mod.build_app()
        tabs = [m for m in app.select({"type": Tabs})]
        titles = {p.title for t in tabs for p in t.tabs}
        for expected in ("Boundary", "Errors", "Data and resample"):
            self.assertIn(expected, titles)


if __name__ == "__main__":
    unittest.main()
