"""Smoke test: the app builds and its tab titles are present."""
import unittest


class TestSmoke(unittest.TestCase):
    def test_t_smoke_01_app_builds(self):
        """AC5: build_app() returns a layout with all six tab titles."""
        import grid_world
        app = grid_world.build_app()
        titles = []
        for m in app.select({"type": object}):
            t = getattr(m, "title", None)
            if isinstance(t, str):
                titles.append(t)
        for name in ("Learn", "Values", "Single update", "Layout", "Walk", "Compare"):
            self.assertIn(name, titles)


if __name__ == "__main__":
    unittest.main()
