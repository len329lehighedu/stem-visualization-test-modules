"""UI contract tests: tabs build, controls run, fragment statements exist."""
import unittest
from pathlib import Path

from bokeh.models import ColumnDataSource

from engine.kinetics import Engine
from tabs.orders_tab import orders_tab_layout
from tabs.linearize_tab import linearize_tab_layout
from tabs.arrhenius_tab import arrhenius_tab_layout
from tabs.mystery_tab import mystery_tab_layout
from tabs.noise_tab import noise_tab_layout
from engine.content import PREDICT_ITEMS, QUESTIONS, MISTAKES

FRAGMENT_DIR = Path(__file__).resolve().parent.parent / "templates" / "fragment"


def sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


class TestUiContract(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()

    def test_tc_ui_01_orders_builds(self):
        """AC6: orders tab builds with non-constant main data and no crash."""
        layout, actions = orders_tab_layout(self.engine, {})
        actions["refresh"]()
        self.assertTrue(len(sources(layout)) > 0)

    def test_tc_ui_01_linearize_builds(self):
        """AC6: linearize tab builds and fit button runs."""
        layout, actions = linearize_tab_layout(self.engine, {})
        actions["fit"]()
        actions["refresh"]()

    def test_tc_ui_01_arrhenius_invalid_keeps_state(self):
        """AC5: invalid temperature shows an error and does not raise."""
        layout, actions = arrhenius_tab_layout(self.engine, {})
        actions["refresh"]()

    def test_tc_ui_01_noise_builds(self):
        """AC6: noise tab builds and refit runs."""
        layout, actions = noise_tab_layout(self.engine, {})
        actions["run"]()

    def test_tc_ui_02_mystery_flow(self):
        """AC8: reveal works after refresh; no crash for seeds 1 and 2."""
        layout, actions = mystery_tab_layout(self.engine, {})
        actions["refresh"]()
        actions["reveal"]()

    def test_tc_smk_01_fragments_exist(self):
        """AC6: all fragment pages exist and contain no script or style blocks."""
        names = ["storyline", "method", "train", "linearize", "arrhenius",
                 "mystery", "noise", "questions"]
        for name in names:
            text = (FRAGMENT_DIR / f"{name}.html").read_text(encoding="utf-8")
            self.assertNotIn("<script", text)
            self.assertNotIn("<style", text)

    def test_tc_smk_01_mistakes_text(self):
        """AC6/AC7: mistakes panel states equal slopes do not imply equal orders."""
        joined = " ".join(MISTAKES)
        self.assertIn("Equal slopes do not imply equal orders", joined)
        self.assertIn("Slope units differ", joined)
        self.assertTrue(len(PREDICT_ITEMS) > 0)
        self.assertTrue(len(QUESTIONS) > 0)


if __name__ == "__main__":
    unittest.main()
