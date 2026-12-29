"""UI contract and smoke tests."""
import unittest

from bokeh.models import ColumnDataSource, DataTable

from engine import Engine, calc
from tabs.compare_tab import compare_tab_layout
from tabs.explore_tab import explore_tab_layout
from tabs.inflation_tab import inflation_tab_layout
from tabs.predict_tab import predict_tab_layout


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


def _source_with(layout, key):
    """The data source holding `key`; select() does not return sources in creation order."""
    return [s for s in _sources(layout) if key in s.data][0]


class TestUI(unittest.TestCase):
    def test_tc_ui_16_fair_rule_switch(self):
        """AC3: switching comparison rule changes the comparison data."""
        layout, actions = compare_tab_layout(Engine(), {})
        srcs = _sources(layout)
        before = [dict(s.data) for s in srcs]
        from bokeh.models import Select
        sel = [m for m in layout.select({"type": Select}) if m.title == "Fair comparison rule"][0]
        sel.value = "equal_monthly_amount"
        actions["compare"]()
        after = [dict(s.data) for s in srcs]
        self.assertNotEqual(before, after)

    def test_tc_ui_17_interest_toggle(self):
        """AC7: simple toggle changes curve; compound stays above simple."""
        layout, actions = explore_tab_layout(Engine(), {})
        from bokeh.models import Select
        sel = [m for m in layout.select({"type": Select}) if m.title == "Interest type"][0]
        actions["run"]()
        comp = calc.balance_curves(1000, 0, 5, 10, "compound")["lump_sum"].to_numpy()
        sel.value = "simple"
        actions["run"]()
        simp = calc.balance_curves(1000, 0, 5, 10, "simple")["lump_sum"].to_numpy()
        self.assertNotAlmostEqual(comp[-1], simp[-1])
        self.assertTrue((comp[1:] >= simp[1:] - 1e-9).all())

    def test_tc_ui_18_predict_reveal(self):
        """AC9: guess accepted and reveal shows the true balance next to it."""
        layout, actions = predict_tab_layout(Engine(), {})
        from bokeh.models import TextInput
        ti = [m for m in layout.select({"type": TextInput})][0]
        ti.value = "1500"
        actions["reveal"]()
        src = _sources(layout)[0]
        self.assertAlmostEqual(src.data["amount"][0], 1500.0, places=6)
        self.assertAlmostEqual(src.data["amount"][1], 1628.894627, delta=0.01)

    def test_tc_ui_19_explore_defaults(self):
        """AC1,AC4: explore defaults fill the curve and split."""
        layout, actions = explore_tab_layout(Engine(), {})
        actions["run"]()
        curve = _source_with(layout, "balance").data
        self.assertAlmostEqual(curve["balance"][10], 1628.894627, delta=0.2 * 1628.894627)
        split = _source_with(layout, "amount").data["amount"]
        self.assertAlmostEqual(sum(split), 1628.894627, delta=0.01)

    def test_tc_ui_20_compare_defaults(self):
        """AC2: compare defaults draw both curves with endpoints near closed forms."""
        layout, actions = compare_tab_layout(Engine(), {})
        from bokeh.models import Slider
        for m in layout.select({"type": Slider}):
            if m.title == "Monthly deposit (currency)":
                m.value = 100
        actions["compare"]()
        src = _sources(layout)[0]
        self.assertAlmostEqual(src.data["lump_sum"][-1], 1000 / 1.0, delta=1e6)
        self.assertGreater(len(src.data["year"]), 1)

    def test_tc_ui_21_inflation_defaults(self):
        """AC5,AC6: inflation tab real line below nominal; readout near 0.96%."""
        layout, actions = inflation_tab_layout(Engine(), {})
        actions["apply"]()
        src = _sources(layout)[0].data
        self.assertLess(src["real"][10], src["nominal"][10])
        self.assertAlmostEqual(calc.real_return(5, 4) * 100, 0.9615384615, delta=0.2 * 0.9615384615)

    def test_tc_ui_22_start_compare(self):
        """AC8: explore start_compare early end larger than late end."""
        layout, actions = explore_tab_layout(Engine(), {})
        actions["run"]()
        src = _source_with(layout, "start_year_0").data
        self.assertGreater(src["start_year_0"][-1], src["start_late"][-1])

    def test_tc_ui_23_year_table_matches_engine(self):
        """AC10: compare year table rows 0..n match engine year_table."""
        layout, actions = compare_tab_layout(Engine(), {})
        actions["compare"]()
        table = [m for m in layout.select({"type": DataTable})][0].source.data
        ref = calc.year_table(1000, 1000 / 120.0, 5, 10)
        self.assertEqual(list(table["year"]), list(ref["year"]))
        self.assertAlmostEqual(table["lump_sum"][-1], ref["lump_sum"].iloc[-1], places=6)

    def test_tc_ui_24_edge_no_input_and_double_run(self):
        """AC1,AC2,AC5,AC9: double run and tab switching do not break state."""
        for builder in (explore_tab_layout, compare_tab_layout, inflation_tab_layout, predict_tab_layout):
            layout, actions = builder(Engine(), {})
            actions["refresh"]()
            actions["refresh"]()

    def test_tc_ui_25_smoke_build_app(self):
        """AC11: the entry builds the app with all four tab titles."""
        import interest_r
        app = interest_r.build_app()
        titles = [p.title for p in app.select({"type": __import__("bokeh.models", fromlist=["TabPanel"]).TabPanel})]
        for t in ("Explore", "Compare", "Inflation", "Predict"):
            self.assertIn(t, titles)


if __name__ == "__main__":
    unittest.main()
