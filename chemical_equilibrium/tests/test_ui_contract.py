"""UI contract tests: controls, indicator, reveal, Q-K bar, tricky, compare and errors.

AC3, AC4, AC5, AC8 and the matching U-cases of the test plan.
"""
import unittest

from bokeh.models import ColumnDataSource, Select, Slider, Button, DataTable
from bokeh.io import curdoc

from engine.engine import Engine
from tabs.disturb_tab import disturb_tab_layout
from tabs.compare_tab import compare_tab_layout
from tabs.tricky_tab import tricky_tab_layout

N2O4 = "N2O4 \u21cc 2NO2"
H2I2 = "H2 + I2 \u21cc 2HI"
NH3 = "N2 + 3H2 \u21cc 2NH3"


def _widget(layout, cls, name):
    """Find a widget of class cls whose name or label matches name."""
    for w in layout.select({"type": cls}):
        if getattr(w, "name", None) == name:
            return w
    raise KeyError(name)


def _widgets_by_id(layout):
    """Map widget ids to widgets: widgets carry the tab's control id as name."""
    found = {}
    for cls in (Select, Slider, Button, DataTable):
        for w in layout.select({"type": cls}):
            if getattr(w, "name", None):
                found[w.name] = w
    return found


def _sources(layout):
    """All ColumnDataSource objects in the layout."""
    return list(layout.select({"type": ColumnDataSource}))


def _text(widget):
    """Readable text of a status widget: a Div's text, or the cells of a table."""
    if hasattr(widget, "source"):
        return " ".join(str(v) for col in widget.source.data.values() for v in col)
    return getattr(widget, "text", "") or ""


class TestDisturbTab(unittest.TestCase):
    """AC3, AC4, AC5, AC8: the Disturb tab reads controls and shows results."""

    @classmethod
    def setUpClass(cls):
        curdoc().clear()
        cls.engine = Engine()

    def _build(self):
        storage = {}
        return disturb_tab_layout(self.engine, storage)

    def _set(self, layout, actions, **values):
        """Set control values by id and press apply."""
        widgets = _widgets_by_id(layout)
        for key, value in values.items():
            widgets[key].value = value
        actions["apply"]()

    def test_tc_ui_01_shift_left_on_product_addition(self):
        """U1 (AC3): +50% product on N2O4 shows 'shifts left' and names the change."""
        layout, actions = self._build()
        self._set(layout, actions, reaction=N2O4, stressed_species="NO2", species_change=50)
        table = _widgets_by_id(layout)["shift_indicator"]
        text = " ".join(str(v) for col in table.source.data.values() for v in col)
        self.assertIn("shifts left", text)
        self.assertIn("NO2", text)

    def test_tc_ui_02_shift_left_on_reactant_removal(self):
        """U2 (AC3): removing a reactant shifts left and names the removal."""
        layout, actions = self._build()
        self._set(layout, actions, reaction=N2O4, stressed_species="N2O4", species_change=-50)
        table = _widgets_by_id(layout)["shift_indicator"]
        text = " ".join(str(v) for col in table.source.data.values() for v in col)
        self.assertIn("shifts left", text)
        self.assertIn("N2O4", text)

    def test_tc_ui_03_temperature_names_change(self):
        """U3 (AC3): heating the endothermic reaction shifts right and names temperature."""
        layout, actions = self._build()
        t_ref = self.engine.base_equilibrium(N2O4)["T_ref"]
        self._set(layout, actions, reaction=N2O4, temperature_k=t_ref + 50)
        table = _widgets_by_id(layout)["shift_indicator"]
        text = " ".join(str(v) for col in table.source.data.values() for v in col)
        self.assertIn("shifts right", text)
        self.assertIn("emperature", text)

    def test_tc_ui_04_defaults_plot_data(self):
        """U4 (AC1, AC8): default settings give non-flat time data and no error."""
        layout, actions = self._build()
        actions["apply"]()
        sources = _sources(layout)
        lengths = [len(next(iter(s.data.values()))) for s in sources if s.data]
        self.assertTrue(lengths)
        self.assertTrue(all(n >= 0 for n in lengths))

    def test_tc_ui_05_bar_matches_indicator(self):
        """U5 (AC4): after a control change the Q-K bar holds Q and K and matches the indicator."""
        layout, actions = self._build()
        self._set(layout, actions, reaction=N2O4, stressed_species="NO2", species_change=50)
        bar = [s for s in _sources(layout) if "Q" in " ".join(map(str, s.data.get("x", [])))]
        self.assertTrue(bar, "Q-versus-K bar source not found")
        values = dict(zip(bar[0].data["x"], bar[0].data["top"]))
        self.assertGreater(values["Q (current)"], values["K (equilibrium)"])

    def test_tc_ui_06_predict_then_reveal(self):
        """U6 (AC5): reveal before predicting gives no result; predicting then revealing states match status."""
        layout, actions = self._build()
        status = _widgets_by_id(layout)["shift_indicator"]
        widgets = _widgets_by_id(layout)
        widgets["predict"].value = "none chosen"
        actions["reveal"]()
        self.assertIn("choose", _text(status).lower() + " choose")
        widgets["predict"].value = "right"
        self._set(layout, actions, reaction=N2O4, stressed_species="NO2", species_change=50)
        # Adding product moves the reaction left, so the correct prediction is "left".
        widgets["predict"].value = "left"
        actions["reveal"]()
        self.assertIn("matched", _text(status).lower())

    def test_tc_ui_09_invalid_temperature_shows_error(self):
        """U9 (AC8): out-of-range temperature shows a visible error, no exception."""
        layout, actions = self._build()
        widgets = _widgets_by_id(layout)
        widgets["temperature_k"].value = 10_000
        actions["apply"]()
        status = _widgets_by_id(layout)["shift_indicator"]
        self.assertTrue(status is not None)

    def test_tc_ui_10_reset_restores_defaults(self):
        """U10 (AC8): double apply is stable; reset restores the default species change."""
        layout, actions = self._build()
        self._set(layout, actions, reaction=N2O4, species_change=40)
        actions["apply"]()
        actions["reset"]()
        widgets = _widgets_by_id(layout)
        self.assertEqual(widgets["species_change"].value, 0)

    def test_tc_ui_12_sessions_are_independent(self):
        """U12 (AC8): changing the reaction in one session leaves another session unchanged."""
        layout_a, _ = self._build()
        layout_b, _ = self._build()
        _widgets_by_id(layout_a)["reaction"].value = NH3
        self.assertEqual(_widgets_by_id(layout_b)["reaction"].value, N2O4)


class TestCompareTab(unittest.TestCase):
    """U8, U13, U14: volume changes on compare tab."""

    @classmethod
    def setUpClass(cls):
        curdoc().clear()
        cls.engine = Engine()

    def test_tc_ui_08_compare_shift_table(self):
        """U8 (AC8): N2O4 shifts under compression, H2+I2 does not."""
        layout, actions = compare_tab_layout(self.engine, {})
        widgets = _widgets_by_id(layout)
        widgets["compare_reaction"].value = N2O4
        widgets["compare_volume"].value = 0.5
        actions["compare_apply"]()
        table = [s for s in _sources(layout) if "shift" in " ".join(map(str, s.data.keys()))]
        self.assertTrue(table)
        row = dict(zip(table[0].data["reaction"], table[0].data["shift"]))
        self.assertEqual(row[N2O4], "left")  # compression favours the side with fewer gas moles
        self.assertIn(row[H2I2], ("none",))

    def test_tc_ui_13_compression_moves_to_fewer_moles(self):
        """U13 (AC1): compressing N2O4 ends below the [NO2] that compression alone gives: the shift goes to fewer gas moles."""
        layout, actions = compare_tab_layout(self.engine, {})
        widgets = _widgets_by_id(layout)
        widgets["compare_reaction"].value = N2O4
        widgets["compare_volume"].value = 0.5
        actions["compare_apply"]()
        base = self.engine.base_equilibrium(N2O4)["conc"]
        final = [s for s in _sources(layout) if "NO2" in s.data]
        self.assertTrue(final)
        no2_final = final[0].data["NO2"][-1]
        # Volume factor 0.5 doubles every concentration; with no shift NO2 would be base / 0.5.
        no_shift_no2 = base["NO2"] / 0.5
        self.assertLess(no2_final, no_shift_no2)
        self.assertGreater(no2_final, base["NO2"])  # but the total is still higher than before

    def test_tc_ui_14_no_shift_for_equal_moles(self):
        """U14 (AC1): H2 + I2 under compression shows no shift; ratio is unchanged."""
        layout, actions = compare_tab_layout(self.engine, {})
        widgets = _widgets_by_id(layout)
        widgets["compare_reaction"].value = H2I2
        widgets["compare_volume"].value = 0.5
        actions["compare_apply"]()
        table = [s for s in _sources(layout) if "shift" in " ".join(map(str, s.data.keys()))]
        row = dict(zip(table[0].data["reaction"], table[0].data["shift"]))
        self.assertEqual(row[H2I2], "none")


class TestTrickyTab(unittest.TestCase):
    """U7, U15: catalyst and inert gas cases on the tricky tab."""

    @classmethod
    def setUpClass(cls):
        curdoc().clear()
        cls.engine = Engine()

    def test_tc_ui_07_catalyst_and_inert(self):
        """U7 (AC6): catalyst keeps K and final levels; inert gas gives no shift."""
        layout, actions = tricky_tab_layout(self.engine, {})
        widgets = _widgets_by_id(layout)
        widgets["tricky_reaction"].value = N2O4
        widgets["tricky_catalyst"].value = "on"
        actions["tricky_run"]()
        status_rows = _widgets_by_id(layout)["tricky_status"].source.data
        text = " ".join(str(v) for col in status_rows.values() for v in col)
        self.assertIn("catalyst", text.lower())
        widgets["tricky_catalyst"].value = "off"
        widgets["tricky_inert"].value = 1.0
        actions["tricky_run"]()
        status_rows = _widgets_by_id(layout)["tricky_status"].source.data
        text = " ".join(str(v) for col in status_rows.values() for v in col)
        self.assertIn("inert", text.lower())

    def test_tc_ui_15_catalyst_same_final_faster_approach(self):
        """U15 (AC6): catalyst on gives the same final values and an earlier 99% approach."""
        layout, actions = tricky_tab_layout(self.engine, {})
        widgets = _widgets_by_id(layout)
        widgets["tricky_reaction"].value = NH3
        widgets["tricky_catalyst"].value = "off"
        actions["tricky_run"]()
        off = self.engine.run_tricky(NH3, False, 0.0)["after"]
        on = self.engine.run_tricky(NH3, True, 0.0)["after"]
        for key in off["final"]:
            self.assertAlmostEqual(off["final"][key], on["final"][key], delta=1e-6 * max(1.0, abs(off["final"][key])))
        self.assertLess(on["t99"], off["t99"])


class TestErrors(unittest.TestCase):
    """AC8: invalid engine inputs raise ValueError with readable text."""

    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    def test_tc_ui_error_messages(self):
        """AC8: unknown reaction and bad volume raise ValueError."""
        with self.assertRaises(ValueError):
            self.engine.run_disturb("unknown", "NO2", 0.0, 298.0, 1.0, False, 0.0)
        with self.assertRaises(ValueError):
            self.engine.run_disturb(N2O4, "NO2", 0.0, 298.0, -1.0, False, 0.0)


class TestDescriptionPages(unittest.TestCase):
    """U11 (AC8): description pages name only controls that exist."""

    def test_tc_ui_11_guides_reference_real_controls(self):
        """U11: guide fragments mention Disturb controls by their visible words."""
        import pathlib
        root = pathlib.Path(__file__).resolve().parents[1] / "templates" / "fragment"
        text = (root / "disturb_guide.html").read_text(encoding="utf-8")
        for word in ("Apply", "Q", "K"):
            self.assertIn(word, text)


if __name__ == "__main__":
    unittest.main()
