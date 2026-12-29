"""Smoke test: the app builds and its tab titles are present."""

import unittest


class TestSmoke(unittest.TestCase):
    """Build the full app once and check the tab titles."""

    def test_smoke_build_app(self):
        """AC3, AC5, AC6, AC7, AC8: the app builds with all three tabs."""
        import randomwalk_m
        app = randomwalk_m.build_app()
        titles = [t.title for t in app.tabs]
        for title in ("Simulate", "Spread", "Guess"):
            self.assertIn(title, titles)


if __name__ == "__main__":
    unittest.main()
