"""AC1, AC6, AC7, AC10, AC9: the user flow through the tabs with one shared storage."""
import base64
import unittest

import numpy as np
from bokeh.models import ColumnDataSource, FileInput, Select

from engine.model import Engine
from tabs.data_tab import data_tab_layout
from tabs.loadings_tab import loadings_tab_layout
from tabs.scaling_tab import scaling_tab_layout


def all_text(layout):
    """Text of every Div in a layout, joined: the status lines are spread over several Divs."""
    from bokeh.models import Div
    return " ".join(str(d.text) for d in layout.select({"type": Div}))


def find(layout, cls):
    return list(layout.select({"type": cls}))


class TestUploadFlow(unittest.TestCase):
    def test_upload_standardize_and_colour_flow(self):
        """AC1,AC6,AC10: upload a CSV, run PCA on the training tab, change standardize, colour by a text column."""
        storage = {}
        eng = Engine()
        data_layout, data_actions = data_tab_layout(eng, storage)
        load_layout, load_actions = loadings_tab_layout(eng, storage)
        scale_layout, scale_actions = scaling_tab_layout(eng, storage)

        csv = "big,small,label\n1000,1,a\n2000,2,b\n3000,2,a\n4000,4,b\n5000,3,a\n"
        file_input = find(data_layout, FileInput)[0]
        file_input._property_values["value"] = base64.b64encode(csv.encode()).decode()
        file_input.trigger("value", None, file_input.value)
        source_select = [s for s in find(data_layout, Select) if s.title == "Data source"][0]
        source_select.value = "uploaded CSV"
        data_actions["run"]()
        self.assertIn("fit", storage)
        self.assertEqual(storage["columns"], ["big", "small"])

        std_select = [s for s in find(scale_layout, Select) if s.title.startswith("Standardize")][0]
        std_select.value = "no"
        self.assertFalse(storage["standardize"])
        self.assertFalse(storage["fit"]["standardize"])
        self.assertGreaterEqual(abs(storage["fit"]["loadings"][0][0]), 0.99)

        colour = [s for s in find(load_layout, Select) if s.title.startswith("Colour")][0]
        colour.value = "label"
        load_actions["refresh"]()
        self.assertIn("label", colour.options)
        self.assertEqual(storage["fit"]["loadings"].shape[0], 2)

    def test_walkthrough_button_loads_example(self):
        """AC9: the walkthrough button selects the built-in example and runs PCA."""
        storage = {}
        layout, actions = data_tab_layout(Engine(), storage)
        actions["walkthrough"]()
        self.assertIn("fit", storage)
        self.assertIn("Walkthrough started", all_text(layout))


if __name__ == "__main__":
    unittest.main()
