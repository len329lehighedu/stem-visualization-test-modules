"""Smoke test: the entry builds the app and every tab title appears."""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


class TestSmoke(unittest.TestCase):
    """AC3 smoke: the app builds and shows the tab titles."""

    def test_tc_s1_app_builds_with_tab_titles(self):
        """S1 (AC3): build_app() returns a layout that contains the four tab titles."""
        from bokeh.models import Tabs
        import sindy2_v

        app = sindy2_v.build_app()
        self.assertIsNotNone(app)
        tabs = list(app.select({"type": Tabs}))
        titles = [tab.title for tab in tabs[0].tabs] if tabs else []
        text = repr(tabs)
        for title in ("Data", "Discover", "Compare", "Test"):
            self.assertTrue(title in titles or title in text, f"missing tab title {title}")


if __name__ == "__main__":
    unittest.main()
