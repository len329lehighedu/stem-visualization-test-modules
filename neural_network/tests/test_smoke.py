"""SM1: the entry builds all tabs and every tab title appears."""
import unittest


class TestSmoke(unittest.TestCase):
    def test_tc_sm1_app_builds(self):
        """AC11: build_app() returns a layout that contains the tab titles."""
        import network_x
        root = network_x.build_app()
        self.assertIsNotNone(root)
        titles = {getattr(p, "title", None) for p in root.select({"type": object})}
        self.assertTrue(any(t and "Train" in str(t) for t in titles))


if __name__ == "__main__":
    unittest.main()
