"""Smoke test: the full app builds and includes the three tab titles."""

import unittest

import pixels_r


class TestSmoke(unittest.TestCase):

    def test_tc_eng_23_app_builds(self):
        """AC1-AC9: build_app succeeds and lists the tab titles."""
        app = pixels_r.build_app()
        titles = [getattr(t, "title", "") for t in getattr(app, "tabs", [])]
        for expected in ("Draw & filter", "Worked sum", "Edges & scaling"):
            self.assertIn(expected, titles)


if __name__ == "__main__":
    unittest.main()
