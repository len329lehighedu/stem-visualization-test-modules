"""Smoke test: build_app() returns four tabs."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestSmoke(unittest.TestCase):

    def test_build_app_has_four_tabs(self):
        import importlib.util
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "OCM_catalysis.py")
        spec = importlib.util.spec_from_file_location("ocm_entry_smoke", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        app = module.build_app()
        self.assertEqual(len(app.tabs), 4)


if __name__ == "__main__":
    unittest.main()
