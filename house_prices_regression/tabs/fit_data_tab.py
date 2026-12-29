"""Fit and data tab: download, upload, least-squares line and residuals."""

import base64

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import (Button, ColumnDataSource, DataTable, Div, FileInput,
                          NumberFormatter, Select, Slider, TableColumn)
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, status_div, ok, error, section_label
from engine.data import ALL_FEATURES, REAL_FEATURES
from engine.check_datafile import parse_csv_bytes
from engine.residuals import ols_line

TAB = {"id": "fit_data", "title": "Fit and data", "order": 1}

FEATURE_OPTIONS = {
    "all six real features": ALL_FEATURES,
    "real features only": REAL_FEATURES,
    "sqft only": ["sqft"],
}


def fit_data_tab_layout(engine, storage):
    """Build the Fit and data tab; returns (layout, actions)."""
    status = status_div()
    download = Button(label="Download houses CSV", button_type="primary", width=CONTROL_WIDTH)
    upload = FileInput(accept=".csv", width=CONTROL_WIDTH)
    test_fraction = Slider(start=0.2, end=0.5, value=0.3, step=0.05,
                           title="Test fraction", width=CONTROL_WIDTH)
    features = Select(title="Features", value="all six real features",
                      options=list(FEATURE_OPTIONS), width=CONTROL_WIDTH)

    src_houses = ColumnDataSource(data=dict(x=[], y=[]))
    src_line = ColumnDataSource(data=dict(x=[], y=[]))
    src_resid = ColumnDataSource(data=dict(x0=[], y0=[], x1=[], y1=[]))
    src_table = ColumnDataSource(data=dict(feature=[], dollars=[]))

    plot = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width",
                  title="Price against size with least-squares line",
                  x_axis_label="sqft (square feet)", y_axis_label="price_usd (US dollars)")
    plot.scatter("x", "y", source=src_houses, size=7, color="#1f77b4", legend_label="houses")
    plot.line("x", "y", source=src_line, line_width=3, color="#d62728",
              legend_label="least-squares line")
    plot.segment("x0", "y0", "x1", "y1", source=src_resid, color="#7f7f7f",
                 line_dash="dashed", legend_label="residual segments")
    plot.legend.location = "top_left"

    table = DataTable(source=src_table, width=CONTROL_WIDTH * 2, height=DIAGNOSTIC_HEIGHT,
                      columns=[
                          TableColumn(field="feature", title="Feature"),
                          TableColumn(field="dollars", title="Dollars per unit",
                                      formatter=NumberFormatter(format="0.000")),
                      ])

    def _unpenalized_run():
        config = {"penalty_type": "ridge", "log10_lambda": -3.0, "poly_degree": 1,
                  "selected_features": FEATURE_OPTIONS[features.value],
                  "standardize": True, "add_duplicate": False,
                  "test_fraction": float(test_fraction.value), "random_seed": 0}
        return engine.fit(config), config

    def refresh():
        """Redraw houses, line, residuals and the coefficient table."""
        df = engine.data
        slope, intercept, resid = ols_line(df)
        x = df["sqft"].to_numpy()
        y = df["price_usd"].to_numpy()
        src_houses.data = dict(x=x, y=y)
        xs = np.array([x.min(), x.max()])
        src_line.data = dict(x=xs, y=intercept + slope * xs)
        fitted = intercept + slope * x
        src_resid.data = dict(x0=x, y0=y, x1=x, y1=fitted)
        try:
            run, _ = _unpenalized_run()
            names = run["features"]
            vals = run["unpen_coef_dollars"]
            src_table.data = dict(feature=names, dollars=vals)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        status.text = ok(f"Line: price = {intercept:,.0f} + {slope:,.2f} * sqft")

    def do_download():
        """Write the built-in CSV text to a data URI the learner can save."""
        text = engine.csv_text()
        encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
        status.text = ok("Download ready: houses_sample.csv (CSV text)")
        download_div.text = (f'<a download="houses_sample.csv" href="data:text/csv;base64,'
                             f'{encoded}">Save houses_sample.csv</a>')

    download_div = Div(text="", width=CONTROL_WIDTH)

    def load_upload(raw: bytes):
        """Validate uploaded CSV bytes; a valid file becomes the working data, a bad one leaves it unchanged."""
        try:
            df = parse_csv_bytes(raw)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        engine.set_data(df)
        status.text = ok(f"Loaded {len(df)} houses.")
        refresh()

    def upload_handler(attr, old, new):
        """A file was chosen: decode its base64 text (what Bokeh sends) and load it."""
        try:
            value = upload.value
        except ValueError:  # no file chosen yet: Bokeh raises UnsetValueError
            return
        if not value:
            return
        try:
            raw = base64.b64decode(value)
        except Exception as exc:
            status.text = error(f"Could not decode the upload: {exc}")
            return
        load_upload(raw)

    def do_upload():
        """No-argument action: load the file currently chosen in the widget."""
        upload_handler("value", None, None)

    upload.on_change("value", upload_handler)
    download.on_click(do_download)
    test_fraction.on_change("value", lambda attr, old, new: refresh())
    features.on_change("value", lambda attr, old, new: refresh())

    controls = column(section_label("Data"), download, download_div, upload,
                      test_fraction, features, status,
                      width=CONTROL_WIDTH + 20)
    main = column(plot, section_label("Coefficients"), table, sizing_mode="stretch_width")
    layout = row(controls, main, sizing_mode="stretch_width")
    actions = {"refresh": refresh, "upload": do_upload, "download": do_download,
               "load_upload": load_upload}
    refresh()
    return layout, actions
