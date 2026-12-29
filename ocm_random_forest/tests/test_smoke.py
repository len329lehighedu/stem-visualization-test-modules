"""Smoke test: the app builds and shows the tab titles."""
import unittest


class TestSmoke(unittest.TestCase):
    def test_tc_sm01_app_builds(self):
        """AC8: build_app returns a layout containing the tab titles."""
        import OCM_forest
        root = OCM_forest.build_app()
        self.assertIsNotNone(root)
        titles = [getattr(t, "title", "") for t in root.select({"type": object})
                  if hasattr(t, "title")]
        joined = " ".join(str(t) for t in titles)
        self.assertIn("Explore data", joined)
        self.assertIn("Train forest", joined)


if __name__ == "__main__":
    unittest.main()
