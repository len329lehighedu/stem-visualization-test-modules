"""AC10: colouring the biplot by any column (numeric or text) changes the point colours, not the fit."""
import base64
import unittest

from bokeh.models import FileInput, Select
from bokeh.plotting import figure

from engine.model import Engine
from tabs.data_tab import data_tab_layout
from tabs.loadings_tab import loadings_tab_layout


def find(layout, cls):
    return list(layout.select({"type": cls}))


class TestColourFlow(unittest.TestCase):
    def _upload_and_run(self, storage):
        eng = Engine()
        data_layout, data_actions = data_tab_layout(eng, storage)
        load_layout, load_actions = loadings_tab_layout(eng, storage)
        csv = "x,y,label,score\n1,2,a,10\n2,3,b,20\n3,5,c,30\n4,4,a,40\n5,6,b,50\n"
        file_input = find(data_layout, FileInput)[0]
        file_input._property_values["value"] = base64.b64encode(csv.encode()).decode()
        file_input.trigger("value", None, file_input.value)
        source_select = [s for s in find(data_layout, Select) if s.title == "Data source"][0]
        source_select.value = "uploaded CSV"
        data_actions["run"]()
        self.assertIn("fit", storage)
        return data_layout, load_layout, load_actions

    def _biplot_fill(self, load_layout):
        biplot = [f for f in find(load_layout, figure) if f.title.text.startswith("Biplot")][0]
        scatter = [r for r in biplot.renderers if getattr(r, "glyph", None) is not None and hasattr(r.glyph, "fill_color") and r.glyph.__class__.__name__ == "Scatter"]
        return scatter[0].glyph.fill_color

    def test_colour_by_text_column_maps_factors(self):
        """AC10: picking a text column colours biplot points by factor, and the fit is unchanged."""
        storage = {}
        _, load_layout, load_actions = self._upload_and_run(storage)
        loadings_before = storage["fit"]["loadings"].copy()
        colour = [s for s in find(load_layout, Select) if s.title.startswith("Colour")][0]
        colour.value = "label"
        load_actions["refresh"]()
        fill = self._biplot_fill(load_layout)
        self.assertEqual(getattr(fill, "field", None), "colour_value")
        self.assertIn("a", fill.transform.factors)
        self.assertIn("b", fill.transform.factors)
        self.assertEqual(storage["fit"]["loadings"].tolist(), loadings_before.tolist())

    def test_colour_by_numeric_column_maps_continuous(self):
        """AC10: picking a numeric column colours biplot points on a continuous scale."""
        storage = {}
        _, load_layout, load_actions = self._upload_and_run(storage)
        colour = [s for s in find(load_layout, Select) if s.title.startswith("Colour")][0]
        colour.value = "score"
        load_actions["refresh"]()
        fill = self._biplot_fill(load_layout)
        self.assertEqual(getattr(fill, "field", None), "colour_value")
        self.assertEqual(fill.transform.__class__.__name__, "LinearColorMapper")
        self.assertEqual(list(storage["fit"]["row_index"]), [0, 1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
