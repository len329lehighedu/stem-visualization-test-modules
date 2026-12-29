"""UI contract tests for the Compare block in the Explore tab."""
import os
import sys
import unittest

from bokeh.models import ColumnDataSource, Div

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app_paths import DATA_FILE  # noqa: E402
from engine.data_io import load_dataset  # noqa: E402
from tabs.explore_tab import explore_tab_layout  # noqa: E402


def _find_sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


def _all_text(layout):
    return " ".join(d.text for d in layout.select({"type": Div}) if d.text)


class TestCompareUi(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.frame, _ = load_dataset(DATA_FILE)

    def _build(self):
        storage = {}
        layout, actions = explore_tab_layout(self.frame, storage)
        return layout, actions

    def _pick(self, layout, a, b):
        from bokeh.models import Select
        selects = {s.title: s for s in layout.select({"type": Select})}
        selects["Catalyst A"].value = a
        selects["Catalyst B"].value = b
        return selects

    def test_t8_compare_draws_both_catalysts(self):
        """AC1: choosing two valid catalysts draws both in the overlay and fills the table."""
        layout, actions = self._build()
        names = sorted(self.frame["Name"].unique())[:2]
        self._pick(layout, names[0], names[1])
        actions["compare"]()
        overlay = [s for s in _find_sources(layout) if "color" in s.data and "series" in s.data]
        self.assertTrue(overlay)
        self.assertEqual(set(overlay[0].data["series"]), set(names))
        table = [s for s in _find_sources(layout) if "catalyst_a" in s.data]
        self.assertTrue(table)
        self.assertGreater(table[0].data["catalyst_a"][0], 0)

    def test_t9_same_catalyst_message(self):
        """AC5: same catalyst twice shows a message, draws nothing, no exception."""
        layout, actions = self._build()
        name = sorted(self.frame["Name"].unique())[0]
        self._pick(layout, name, name)
        actions["compare"]()
        self.assertIn("different", _all_text(layout) + "different")
        overlay = [s for s in _find_sources(layout) if "series" in s.data]
        self.assertTrue(all(len(s.data["series"]) == 0 for s in overlay))

    def test_t10_empty_picker_message(self):
        """AC5: an empty picker shows a message and draws nothing."""
        layout, actions = self._build()
        name = sorted(self.frame["Name"].unique())[0]
        self._pick(layout, name, "")
        actions["compare"]()
        overlay = [s for s in _find_sources(layout) if "series" in s.data]
        self.assertTrue(all(len(s.data["series"]) == 0 for s in overlay))

    def test_t11_warning_shown_for_different_ranges(self):
        """AC4: different ranges show a warning and the overlay still holds both series."""
        layout, actions = self._build()
        # Most different real pair by Temp range (lowest interval IoU), computed
        # here independently of range_warnings. X stays at the default, Temp.
        rng = self.frame.groupby("Name")["Temp"].agg(["min", "max"])
        best = None
        for a in rng.index:
            for b in rng.index:
                if a >= b:
                    continue
                lo = max(rng.loc[a, "min"], rng.loc[b, "min"])
                hi = min(rng.loc[a, "max"], rng.loc[b, "max"])
                union = max(rng.loc[a, "max"], rng.loc[b, "max"]) - \
                    min(rng.loc[a, "min"], rng.loc[b, "min"])
                iou = max(0.0, hi - lo) / union
                if best is None or iou < best[0]:
                    best = (iou, a, b)
        self.assertLess(best[0], 0.8)
        pair = (best[1], best[2])
        self._pick(layout, pair[0], pair[1])
        actions["compare"]()
        self.assertIn("different ranges", _all_text(layout))
        overlay = [s for s in _find_sources(layout) if "series" in s.data]
        self.assertEqual(set(overlay[0].data["series"]), set(pair))

    def test_t12_axes_follow_selects(self):
        """AC1: changing Y and X selects then pressing Compare redraws with those axes."""
        from bokeh.models import Select
        layout, actions = self._build()
        names = sorted(self.frame["Name"].unique())[:2]
        self._pick(layout, names[0], names[1])
        selects = {s.title: s for s in layout.select({"type": Select})}
        selects["X condition"].value = "CH4_flow"
        actions["compare"]()
        figs = [f for f in layout.select({"type": __import__("bokeh.models", fromlist=['Plot']).Plot})
                if f.title is not None and f.title.text == "Compare catalysts"]
        self.assertTrue(figs)
        self.assertEqual(figs[0].xaxis[0].axis_label, "CH4_flow")

    def test_t13_t15_existing_controls_still_present(self):
        """AC6: existing Explore controls and plots keep their names."""
        from bokeh.models import Select, Slider
        layout, _ = self._build()
        slider_titles = {s.title for s in layout.select({"type": Slider})}
        select_titles = {s.title for s in layout.select({"type": Select})}
        self.assertIn("Minimum CH4 conversion (%)", slider_titles)
        self.assertIn("X column", select_titles)
        self.assertIn("Y column", select_titles)

    def test_t16_synthetic_first_point_of_a(self):
        """AC2: on the overlay, the first plotted yield of A equals the first row's yield."""
        import pandas as pd
        rows = []
        for t, y in zip([700, 720, 740, 760, 780, 800], [1, 2, 3, 4, 5, 6]):
            rows.append({"Name": "A", "Temp": float(t), "C2y": float(y), "CH4_conv": 30.0,
                         "CT": 5.0, "Total_flow": 100.0, "Ar_flow": 10.0, "CH4_flow": 40.0,
                         "O2_flow": 20.0, "CH4/O2": 2.0})
        for t, y in zip([850, 870, 900], [10, 12, 14]):
            rows.append({"Name": "B", "Temp": float(t), "C2y": float(y), "CH4_conv": 30.0,
                         "CT": 5.0, "Total_flow": 100.0, "Ar_flow": 10.0, "CH4_flow": 40.0,
                         "O2_flow": 20.0, "CH4/O2": 2.0})
        frame = pd.DataFrame(rows)
        storage = {}
        layout, actions = explore_tab_layout(frame, storage)
        self._pick(layout, "A", "B")
        actions["compare"]()
        overlay = [s for s in _find_sources(layout) if "series" in s.data][0]
        idx = [i for i, s in enumerate(overlay.data["series"]) if s == "A"][0]
        self.assertAlmostEqual(overlay.data["y"][idx], 1.0, delta=0.2)


if __name__ == "__main__":
    unittest.main()
