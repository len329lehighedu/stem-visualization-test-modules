"""AC8: the app builds with the Next experiment tab after the five existing tabs."""
import unittest


class TestSmokeNext(unittest.TestCase):
    def test_t21_smoke_app_builds(self):
        """AC8: build_app returns the tab titles, Next experiment after the five original tabs."""
        import OCM_forest
        from module_tabs import find_tabs
        root = OCM_forest.build_app()
        self.assertIsNotNone(root)
        titles = [title for _, title in find_tabs()]
        existing = ["Explore data", "Train forest", "Compare splits",
                    "Error breakdown", "Importance and what-if"]
        for expected in existing:
            self.assertIn(expected, titles)
        self.assertIn("Next experiment", titles)
        for expected in existing:
            self.assertLess(titles.index(expected), titles.index("Next experiment"))


if __name__ == "__main__":
    unittest.main()
