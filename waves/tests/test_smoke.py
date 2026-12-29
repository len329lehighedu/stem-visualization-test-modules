"""Smoke test: the full app builds and lists its tab titles (AC1,AC2,AC5,AC6,AC7,AC8)."""

import unittest


class SmokeTests(unittest.TestCase):
    """Build the app once and check titles are present."""

    def test_tc_smk_01_app_builds(self):
        """Every tab renders and the root layout is created without error."""
        import waves_m
        root = waves_m.build_app()
        self.assertIsNotNone(root)
        titles = [panel.title for panel in root.select({"type": __import__("bokeh.models", fromlist=["TabPanel"]).TabPanel})]
        for expected in ("Single wave", "Motion", "Combining", "Wave types",
                         "Standing waves", "Challenge"):
            self.assertIn(expected, titles)


if __name__ == "__main__":
    unittest.main()
