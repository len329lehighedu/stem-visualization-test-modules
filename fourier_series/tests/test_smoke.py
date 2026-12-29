"""Smoke test: build_app() returns a layout containing the tab titles."""
import unittest

from bokeh.models import Tabs

from fourier_q import build_app


class TestSmoke(unittest.TestCase):
    """AC11: the app builds and includes tab titles."""

    def test_tc_eng_24_smoke_app_builds(self):
        """AC11: build_app returns a layout that includes the tab titles."""
        layout = build_app()
        tabs = list(layout.select({"type": Tabs}))
        self.assertTrue(tabs, "build_app must return a Tabs layout")
        titles = [t.title for t in tabs[0].tabs]
        # The ui_spec titles carry their accents: "Armónicos", not "Armonicos".
        for expected in ("Ondas", "Armónicos", "Gibbs", "Espectros", "Preguntas"):
            self.assertIn(expected, titles)


if __name__ == "__main__":
    unittest.main()
