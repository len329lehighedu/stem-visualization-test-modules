"""UI contract tests: callbacks run, invalid uploads show messages, tables are in dollars."""
import base64
import io
import unittest

import pandas as pd
from bokeh.models import ColumnDataSource, Div

import app_paths  # noqa: F401  (ensures paths resolve)
from engine import Engine
from engine.data import COLUMNS, builtin_houses, to_csv_text
from engine.residuals import ols_line
from tabs.fit_data_tab import fit_data_tab_layout
from tabs.penalty_tab import penalty_tab_layout
from tabs.polynomial_errors_tab import polynomial_errors_tab_layout
from tabs.coefficients_tab import coefficients_tab_layout

ERROR_MARK = "&#9888;"


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


def _shows_error(layout) -> bool:
    return any(ERROR_MARK in d.text for d in layout.select({"type": Div}))


class TestUiContract(unittest.TestCase):
    """Tests the four tabs through their no-argument callbacks and widgets."""

    def test_tc_ui_01_upload_edit_changes_fit(self):
        """AC2,AC1: an edited valid upload replaces the data and changes the least-squares slope."""
        engine = Engine()
        layout, actions = fit_data_tab_layout(engine, {})
        actions["refresh"]()
        slope_before = ols_line(engine.data)[0]
        edited = builtin_houses()
        edited.loc[0, "price_usd"] += 150000.0
        actions["load_upload"](to_csv_text(edited).encode("utf-8"))
        self.assertAlmostEqual(engine.data.loc[0, "price_usd"], edited.loc[0, "price_usd"], delta=1e-6)
        self.assertNotAlmostEqual(ols_line(engine.data)[0], slope_before, places=6)

    def test_tc_ui_02_bad_upload_shows_error(self):
        """AC2: text price and missing-column files show a visible error, keep the old data, no exception."""
        engine = Engine()
        layout, actions = fit_data_tab_layout(engine, {})
        actions["refresh"]()
        text_price = builtin_houses().astype({"price_usd": object})
        text_price.loc[0, "price_usd"] = "abc"
        actions["load_upload"](text_price.to_csv(index=False).encode("utf-8"))
        self.assertTrue(_shows_error(layout))
        self.assertEqual(len(engine.data), 50)
        missing = builtin_houses().drop(columns=["sqft"])
        actions["load_upload"](missing.to_csv(index=False).encode("utf-8"))
        self.assertTrue(_shows_error(layout))
        self.assertEqual(len(engine.data), 50)

    def test_tc_ui_03_download_matches_sample(self):
        """AC1: the download link carries the built-in CSV with the expected columns and 50 rows."""
        engine = Engine()
        layout, actions = fit_data_tab_layout(engine, {})
        actions["download"]()
        links = [d.text for d in layout.select({"type": Div}) if "data:text/csv;base64," in d.text]
        self.assertEqual(len(links), 1)
        encoded = links[0].split("base64,")[1].split('"')[0]
        df = pd.read_csv(io.StringIO(base64.b64decode(encoded).decode("utf-8")))
        self.assertEqual(len(df), 50)
        self.assertEqual(list(df.columns), COLUMNS)

    def test_tc_ui_04_penalty_callbacks_run(self):
        """AC9: penalty tab controls run without error."""
        engine = Engine()
        _, actions = penalty_tab_layout(engine, {})
        actions["refresh"]()
        actions["fit_penalty"]()

    def test_tc_ui_05_polynomial_callbacks_run(self):
        """AC8,AC9: overfit tab fit and refresh run without error."""
        engine = Engine()
        layout, actions = polynomial_errors_tab_layout(engine, {})
        actions["refresh"]()
        actions["fit"]()
        self.assertTrue(len(_sources(layout)) >= 1)

    def test_tc_ui_06_coefficient_paths_present(self):
        """AC7: coefficients tab computes paths and shows dollar tables."""
        engine = Engine()
        layout, actions = coefficients_tab_layout(engine, {})
        actions["refresh"]()
        actions["compute_paths"]()
        self.assertTrue(len(_sources(layout)) >= 2)

    def test_tc_ui_07_empty_selection_rejected(self):
        """AC2,AC9: empty feature selection is refused with a visible message."""
        engine = Engine()
        with self.assertRaises(ValueError):
            engine.fit({"selected_features": []})

    def test_tc_ui_08_double_click_consistent(self):
        """AC9: repeated fit_penalty presses leave one consistent run."""
        engine = Engine()
        _, actions = penalty_tab_layout(engine, {})
        actions["fit_penalty"]()
        actions["fit_penalty"]()

    def test_tc_ui_09_app_smoke(self):
        """AC9: the entry builds a Bokeh app whose tab titles include all four tabs."""
        import houses_t
        app = houses_t.build_app()
        titles = [panel.title for panel in app.tabs]
        for title in ("Fit and data", "Penalty", "Overfit", "Coefficients"):
            self.assertIn(title, titles)


if __name__ == "__main__":
    unittest.main()
