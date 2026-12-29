"""UI contract and smoke tests for the screening-test module."""

import unittest

from bokeh.models import ColumnDataSource, Div, Plot, Select, Slider, TabPanel

from engine.screening import Engine
from tabs.compare_tab import compare_tab_layout
from tabs.explore_tab import explore_tab_layout
from tabs.quiz_tab import NO_ANSWER, quiz_tab_layout
from tabs.rare_disease_tab import rare_disease_tab_layout


def _find(layout, cls):
    """Return every model of a class in a layout (order is not guaranteed)."""
    return list(layout.select({"type": cls}))


def _slider(layout, prefix):
    """Return the slider whose title starts with prefix; looked up by title, not by position."""
    return [w for w in _find(layout, Slider) if w.title.startswith(prefix)][0]


def _source(layout, column):
    """Return the one ColumnDataSource that holds the named column."""
    return [src for src in _find(layout, ColumnDataSource) if column in src.data][0]


def _plot(layout, title):
    """Return the figure with the given title."""
    return [p for p in _find(layout, Plot) if p.title.text == title][0]


def _quiz_selects(layout):
    """Return the four quiz selects in question order."""
    return sorted([w for w in _find(layout, Select) if w.title.startswith("Question")], key=lambda w: w.title)


class TestExploreTab(unittest.TestCase):
    """Explore tab contract tests."""

    def setUp(self):
        self.layout, self.actions = explore_tab_layout(Engine(), {})
        self.prev = _slider(self.layout, "How common")
        self.sens = _slider(self.layout, "Sensitivity")
        self.spec = _slider(self.layout, "Specificity")

    def test_tc_u1_sliders_update(self):
        """AC1: sliders update the counts when moved."""
        self.prev.value, self.sens.value, self.spec.value = 1, 50, 100
        self.actions["refresh"]()
        table = _source(self.layout, "count")
        self.assertEqual(sum(table.data["count"]), 1000)
        self.assertEqual(table.data["count"], [5, 0, 5, 990])

    def test_tc_u2_defaults(self):
        """AC4: defaults give 1000 dots and matching TP count 90."""
        dot = _source(self.layout, "colour")
        self.assertEqual(len(dot.data["colour"]), 1000)
        table = _source(self.layout, "count")
        self.assertEqual(table.data["count"][0], 90)

    def test_tc_u2_ppv_box(self):
        """AC2: PPV box shows 50 percent at defaults."""
        divs = _find(self.layout, Div)
        texts = [d.text for d in divs if "%" in d.text]
        self.assertTrue(any("50%" in t for t in texts))

    def test_tc_u3_positives_only(self):
        """AC5: positives-only dims the TN and FN dots: 810 TN + 10 FN = 820 dimmed at defaults."""
        select = [w for w in _find(self.layout, Select) if w.title.startswith("Highlight")][0]
        select.value = "positives only"
        self.actions["refresh"]()
        dot = _source(self.layout, "alpha")
        self.assertEqual(sum(1 for a in dot.data["alpha"] if a < 1), 820)

    def test_tc_u8_examples(self):
        """AC8: example selector loads the stated triple into the sliders."""
        select = [w for w in _find(self.layout, Select) if w.title.startswith("Load")][0]
        select.value = "rare cancer screening"
        self.assertEqual((self.prev.value, self.sens.value, self.spec.value), (1, 90, 95))

    def test_tc_u10_no_positives(self):
        """AC4: sensitivity 0 and specificity 100 shows a plain message."""
        self.sens.value = 0
        self.spec.value = 100
        self.actions["refresh"]()
        divs = _find(self.layout, Div)
        self.assertTrue(any("undefined" in d.text for d in divs))


class TestRareDiseaseTab(unittest.TestCase):
    """Rare disease tab contract tests."""

    def test_tc_u4_rare_counts(self):
        """AC6: rare-disease view shows 9 TP and 49 FP."""
        layout, _actions = rare_disease_tab_layout(Engine(), {})
        table = _source(layout, "count")
        self.assertEqual(table.data["count"], [9, 49])

    def test_tc_u12_rare_grid(self):
        """AC4: rare grid has 1000 dots with 9 TP and 49 FP colours."""
        layout, _actions = rare_disease_tab_layout(Engine(), {})
        grid = _source(layout, "colour")
        self.assertEqual(len(grid.data["colour"]), 1000)
        self.assertEqual(grid.data["colour"].count("#c0392b"), 9)
        self.assertEqual(grid.data["colour"].count("#e67e22"), 49)


class TestCompareTab(unittest.TestCase):
    """Compare groups tab contract tests."""

    def test_tc_u5_ppv_bars(self):
        """AC7: PPV bars show about 8 and about 79."""
        layout, _actions = compare_tab_layout(Engine(), {})
        bars = _source(layout, "ppv")
        self.assertAlmostEqual(bars.data["ppv"][0], 8.333333333, delta=1)
        self.assertAlmostEqual(bars.data["ppv"][1], 79.41176471, delta=1)

    def test_tc_u11_grid_counts(self):
        """AC4: low-risk grid has 9 TP and high-risk has 270 TP."""
        layout, _actions = compare_tab_layout(Engine(), {})
        low = _plot(layout, "Low-risk group").renderers[0].data_source
        high = _plot(layout, "High-risk group").renderers[0].data_source
        self.assertEqual(low.data["colour"].count("#c0392b"), 9)
        self.assertEqual(high.data["colour"].count("#c0392b"), 270)


class TestQuizTab(unittest.TestCase):
    """Quiz tab contract tests."""

    def test_tc_u6_quiz_score(self):
        """AC8: correct answers score four; wrong answers score less."""
        layout, actions = quiz_tab_layout(Engine(), {})
        selects = _quiz_selects(layout)
        items = Engine().quiz()
        for sel, item in zip(selects, items):
            sel.value = item["options"][item["correct"]]
        actions["submit"]()
        divs = _find(layout, Div)
        self.assertTrue(any("4 out of 4" in d.text for d in divs))
        for sel in selects:
            sel.value = NO_ANSWER
        actions["submit"]()
        self.assertTrue(any("0 out of 4" in d.text for d in _find(layout, Div)))

    def test_tc_u7_no_answers(self):
        """AC8: submitting with no answers does not crash and scores zero."""
        layout, actions = quiz_tab_layout(Engine(), {})
        actions["submit"]()
        self.assertTrue(any("0 out of 4" in d.text for d in _find(layout, Div)))


class TestSmoke(unittest.TestCase):
    """Smoke test: the entry builds with the tabs found in tabs/."""

    def test_tc_sm1_build_app(self):
        """AC8: build_app returns tabs with titles for each tab."""
        from screening_r import build_app

        root = build_app()
        titles = [t.title for t in root.select({"type": TabPanel})]
        for expected in ("Explore", "Compare groups", "Rare disease", "Quiz"):
            self.assertIn(expected, titles)


if __name__ == "__main__":
    unittest.main()
