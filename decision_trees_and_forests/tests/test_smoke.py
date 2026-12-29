"""Smoke test: the app builds and the tab titles appear (T-SMK-01)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


class TestSmoke(unittest.TestCase):
    """AC1: the full app builds and shows the four tab titles."""

    def test_tc_smk_01_app_builds_with_tabs(self):
        """Calling build_app returns a layout containing the tab titles."""
        import trees_t
        app = trees_t.build_app()
        from bokeh.models import TabPanel
        titles = {panel.title for panel in app.select({"type": TabPanel})}
        for expected in ("Overfit", "Forest", "Data", "Forest overfit"):
            self.assertIn(expected, titles)


if __name__ == "__main__":
    unittest.main()
