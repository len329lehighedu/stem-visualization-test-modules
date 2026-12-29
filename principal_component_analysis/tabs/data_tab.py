"""Data tab: choose a source, upload a CSV, pick numeric columns, run PCA.

The standardize choice is shared through storage["standardize"]: Run PCA reads it,
and the Scaling tab changes it and refits the same run.
"""
import base64

import numpy as np
from bokeh.layouts import column
from bokeh.models import Button, ColumnDataSource, DataTable, Div, FileInput, MultiSelect, Select, TableColumn
from bokeh.plotting import figure

from module_theme import control_panel, draw_points, error, ok, status_div, tab_layout
from engine.check_datafile import to_numeric_series
from engine.formatting import columns_used_text, equal_variance_note

TAB = {"order": 10, "title": "Data"}
SOURCES = ["built-in example", "uploaded CSV"]
WALKTHROUGH_SOURCE = "built-in example"


def data_tab_layout(engine, storage):
    """Build the Data tab and return (layout, actions)."""
    storage.setdefault("datasets", {})
    storage.setdefault("standardize", True)
    source = Select(title="Data source", value=SOURCES[0], options=SOURCES)
    upload = FileInput(accept=".csv", title="Upload CSV (max 5 MB)")
    numeric_pick = MultiSelect(title="Numeric columns to analyse (2 to 30)", value=[], options=[], size=8)
    walkthrough = Button(label="Start the guided walkthrough", button_type="success")
    run = Button(label="Run PCA", button_type="primary")
    status = status_div()
    used = Div(text="")
    check_src = ColumnDataSource(dict(item=[], value=[]))
    check_table = DataTable(
        source=check_src,
        columns=[TableColumn(field="item", title="Check"), TableColumn(field="value", title="Value")],
        height=220, sizing_mode="stretch_width",
    )
    preview_src = ColumnDataSource(dict(x=[], y=[], label=[]))
    preview = figure(title="Raw variables (preview)", sizing_mode="stretch_width", height=420,
                     tools="pan,wheel_zoom,reset")
    draw_points(preview, preview_src, "x", "y", "preview")

    def active_frame():
        if source.value == "uploaded CSV":
            df = storage["datasets"].get("upload")
            if df is None:
                return None, "Upload a CSV file first."
            return df, None
        if "example" not in storage["datasets"]:
            storage["datasets"]["example"] = engine.load_example()
        return storage["datasets"]["example"], None

    def refresh():
        df, msg = active_frame()
        if df is None:
            numeric_pick.options, numeric_pick.value = [], []
            status.text = error(msg or "No data loaded yet.")
            return
        options = engine.numeric_columns(df)
        numeric_pick.options = options
        if not numeric_pick.value or not set(numeric_pick.value) <= set(options):
            numeric_pick.value = options[:30]
        rows, blocked, block_msg = engine.check(df, numeric_pick.value)
        check_src.data = dict(item=[r[0] for r in rows], value=[r[1] for r in rows])
        status.text = error(block_msg) if blocked else ok("Data ready. Press Run PCA.")
        used.text = columns_used_text(numeric_pick.value)
        cols = list(numeric_pick.value)[:4]
        if len(cols) >= 2:
            vals = df[cols].head(300)
            nums = {c: to_numeric_series(vals[c]).to_numpy() for c in cols}
            labels = np.array(df["group"].astype(str).head(300)) if "group" in df.columns else np.array(["data"] * len(vals))
            preview_src.data = dict(x=nums[cols[0]], y=nums[cols[1]], label=labels)
            preview.xaxis.axis_label = f"{cols[0]}"
            preview.yaxis.axis_label = f"{cols[1]}"
        else:
            preview_src.data = dict(x=[], y=[], label=[])

    def on_upload(attr, old, new):
        try:
            raw = base64.b64decode(new)
            df, notices = engine.load_upload(raw, "upload.csv")
        except ValueError as exc:
            status.text = error(str(exc))
            return
        storage["datasets"]["upload"] = df
        numeric_pick.value = []
        if notices:
            status.text = ok(" ".join(notices))
        refresh()

    def run_pca():
        df, msg = active_frame()
        if df is None:
            status.text = error(msg)
            return
        rows, blocked, block_msg = engine.check(df, numeric_pick.value)
        if blocked:
            status.text = error(block_msg)
            return
        try:
            run = engine.fit(df, numeric_pick.value, standardize=storage["standardize"])
        except ValueError as exc:
            status.text = error(str(exc))
            return
        storage.pop("compare", None)
        storage["fit"] = run
        storage["frame"] = df
        storage["columns"] = list(numeric_pick.value)
        text = ["PCA ready on " + str(len(run["columns"])) + " columns."]
        if run["dropped_text"]:
            text.append(run["dropped_text"])
        if run["subsample_text"]:
            text.append(run["subsample_text"])
        note = equal_variance_note(run["eigenvalues"])
        if note:
            text.append(note)
        status.text = ok(" ".join(text))
        used.text = columns_used_text(run["columns"])

    def start_walkthrough():
        source.value = WALKTHROUGH_SOURCE
        refresh()
        run_pca()
        status.text = ok("Walkthrough started on the built-in example. Follow the steps in tab order.")

    source.on_change("value", lambda attr, old, new: refresh())
    upload.on_change("value", on_upload)
    numeric_pick.on_change("value", lambda attr, old, new: refresh())
    walkthrough.on_click(start_walkthrough)
    run.on_click(run_pca)
    refresh()

    panel = control_panel(
        ("Data", [source, upload]),
        ("Columns", [numeric_pick]),
        ("Run", [walkthrough, run, status]),
    )
    main = column(used, check_table, preview, sizing_mode="stretch_width")
    layout = tab_layout(panel, main, intro="Choose a built-in example or upload your own CSV. Pick the numeric columns PCA will use. Nothing leaves your computer.")
    return layout, {"run": run_pca, "walkthrough": start_walkthrough, "refresh": refresh}
