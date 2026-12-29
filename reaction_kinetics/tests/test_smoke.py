"""Smoke test: the app builds and tab titles appear."""
import unittest

from kinetics_t import build_app


class TestSmoke(unittest.TestCase):
    def test_tc_smk_01_app_builds(self):
        """AC6: build_app returns a layout containing the tab titles."""
        app = build_app()
        titles = [getattr(p, "title", "") for p in app.select({"type": object})]
        joined = " ".join(str(t) for t in titles)
        for name in ("Orders", "Linearize", "Temperature", "Mystery", "Noise"):
            self.assertIn(name, joined)


if __name__ == "__main__":
    unittest.main()
