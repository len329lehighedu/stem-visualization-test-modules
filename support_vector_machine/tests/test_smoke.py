"""Smoke test: the full app builds with four tab titles."""
import unittest

from bokeh.models import Tabs

from svm import build_app


class TestSmoke(unittest.TestCase):
    def test_t_smoke_01_build(self):
        """Full app builds and contains the four tab titles."""
        app = build_app()
        titles = []
        for model in app.select({"type": Tabs}):
            titles += [t.title for t in model.tabs]
        for name in ("Boundary", "Margin and C", "Kernels", "Test accuracy"):
            self.assertIn(name, titles)
