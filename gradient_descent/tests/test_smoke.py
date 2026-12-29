"""Smoke test: the app builds and the four tab titles appear."""
import unittest

from descent_x import build_app


class TestSmoke(unittest.TestCase):
    def test_smoke_app_builds(self):
        """AC8: build_app returns a layout containing the four tab titles."""
        layout = build_app()
        titles = {t.title for t in layout.select({"type": __import__("bokeh.models", fromlist=["TabPanel"]).TabPanel})}
        for name in ("Bowl", "Landscapes", "Momentum", "Compare"):
            self.assertIn(name, titles)


if __name__ == "__main__":
    unittest.main()
