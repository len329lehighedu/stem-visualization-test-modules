"""Smoke test: the entry builds and the tab titles are present."""
import unittest


class TestSmoke(unittest.TestCase):
    def test_tc_smoke_01_app_builds(self):
        """AC5: build_app returns tabs with the five titles."""
        import epidemic_v
        app = epidemic_v.build_app()
        titles = {t.title for t in app.select({"type": __import__("bokeh.models", fromlist=["TabPanel"]).TabPanel})}
        for name in ("Spread", "Measures", "Herd threshold", "Compare and tree", "Predict"):
            self.assertIn(name, titles)


if __name__ == "__main__":
    unittest.main()
