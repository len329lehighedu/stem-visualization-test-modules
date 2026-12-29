"""Smoke test: the full app builds and exposes the five tabs."""
import unittest

from bokeh.models import Tabs


class TestSmoke(unittest.TestCase):
    def test_tc_smoke_app_builds_with_tab_titles(self):
        """T29 (AC8): build_app returns Tabs whose titles include Data, Fit, Step, Restarts, No groups."""
        import kmeans_q

        app = kmeans_q.build_app()
        self.assertIsInstance(app, Tabs)
        titles = [t.title for t in app.tabs]
        for expected in ["Data", "Fit", "Step", "Restarts", "No groups"]:
            self.assertIn(expected, titles)


if __name__ == "__main__":
    unittest.main()
