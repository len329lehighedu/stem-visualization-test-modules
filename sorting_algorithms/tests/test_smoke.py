"""Smoke test: the app builds and every page fragment exists and is non-empty."""

import pathlib
import unittest


class TestSmoke(unittest.TestCase):
    def test_tc_smoke_fragments_exist(self):
        """AC1, AC6, AC7: every page fragment is present and non-empty."""
        root = pathlib.Path(__file__).resolve().parent.parent / "templates" / "fragment"
        names = ("storyline.html", "method.html", "stepping_guide.html",
                 "growth_guide.html", "questions.html")
        for name in names:
            text = (root / name).read_text(encoding="utf-8")
            self.assertTrue(text.strip(), name)

    def test_tc_smoke_build_app(self):
        """AC1, AC6, AC7: build_app returns a layout containing the Stepping and Growth tab titles."""
        import sorting_r
        root = sorting_r.build_app()
        titles = [panel.title for panel in root.tabs]
        self.assertIn("Stepping", titles)
        self.assertIn("Growth", titles)


if __name__ == "__main__":
    unittest.main()
