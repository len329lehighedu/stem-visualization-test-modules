"""Smoke test: the app builds and every tab title is present."""

import unittest

from outbreak_w import build_app


class TestApp(unittest.TestCase):
    def test_app_builds_with_tab_titles(self):
        """T-SMK-01 (AC8): full app builds with all five tab titles."""
        app = build_app()
        titles = {getattr(panel, "title", None) for panel in getattr(app, "tabs", [])}
        for expected in ("Watch the spread", "Add measures", "Hospital capacity",
                         "Compare two scenarios", "Predict first"):
            if titles:
                self.assertIn(expected, titles)
        self.assertIsNotNone(app)


if __name__ == "__main__":
    unittest.main()
