"""Data tab: load a CSV or example, check columns, choose missing handling."""
from bokeh.models import (ColumnDataSource, DataTable, TableColumn, Select,
                          FileInput, LabelSet)
from bokeh.plotting import figure
from bokeh.layouts import column, row
from bokeh.models.widgets.tables import NumberFormatter

from engine.examples import EXAMPLE_NAMES
from engine.check_datafile import validate_dataframe, classify_columns
from engine.prepare import missing_options, STRATEGIES
from tabs._shared import status, set_message, load_frame, decode_upload, pick_pair

TAB = {"title": "Data", "order": 1}
# The default example has missing values, so the rows-affected plot shows a difference.
DEFAULT_EXAMPLE = "real_like"


def data_tab_layout(engine, storage):
    """Build the Data tab. Returns (layout, actions)."""
    upload = FileInput(accept=".csv", title="Upload CSV (max 5 MB)", width=300)
    example = Select(title="Or example dataset", value=storage.get("example") or DEFAULT_EXAMPLE,
                     options=[(n, n) for n in EXAMPLE_NAMES], width=300)
    missing = Select(title="Missing values", value=storage.get("missing_strategy", "drop"),
                     options=[(s, s) for s in STRATEGIES], width=300)
    msg = status("")
    check_source = ColumnDataSource(data={"column": [], "type": [], "missing": []})
    check_table = DataTable(
        source=check_source, width=460, height=260,
        columns=[TableColumn(field="column", title="Column"),
                 TableColumn(field="type", title="Type"),
                 TableColumn(field="missing", title="Missing count",
                             formatter=NumberFormatter(format="0"))])
    affected_source = ColumnDataSource(data={"strategy": list(STRATEGIES), "rows": [0, 0, 0],
                                             "label": ["0", "0", "0"]})
    bar = figure(x_range=list(STRATEGIES), height=260, sizing_mode="stretch_width",
                 title="Rows affected by each missing-value choice", toolbar_location=None,
                 y_range=(0, 1))
    bar.vbar(x="strategy", top="rows", width=0.6, source=affected_source, color="#1f77b4")
    labels = LabelSet(x="strategy", y="rows", text="label", text_align="center",
                      y_offset=4, source=affected_source)
    bar.add_layout(labels)
    bar.yaxis.axis_label = "rows affected"
    bar.xaxis.axis_label = "missing-value choice"
    bar.yaxis.ticker.desired_num_ticks = 6

    def refresh():
        try:
            if storage.get("upload_error"):
                raise ValueError(storage["upload_error"])
            frame = load_frame(storage)
            storage["frame"] = frame
            types = classify_columns(frame)
            storage["numeric_columns"] = [c for c, v in types.items() if v["type"] == "numeric"]
            storage["text_columns"] = [c for c, v in types.items() if v["suitable_as_color"]]
            check_source.data = {
                "column": list(types.keys()),
                "type": [v["type"] for v in types.values()],
                "missing": [v["missing_count"] for v in types.values()],
            }
            if len(storage["numeric_columns"]) >= 2:
                x, y, _ = pick_pair(storage, frame)
                opts = missing_options(frame, x, y)
                affected_source.data = {"strategy": list(STRATEGIES),
                                        "rows": [opts[s] for s in STRATEGIES],
                                        "label": [str(opts[s]) for s in STRATEGIES]}
                top = max(opts.values())
                bar.y_range.end = max(1, top * 1.2)
            set_message(msg, "Check complete.")
        except ValueError as exc:
            set_message(msg, str(exc), error=True)

    def on_upload(attr, old, new):
        try:
            check = validate_dataframe(decode_upload(new))
            storage["upload"] = check.frame
            storage["upload_error"] = None
            storage["example"] = None
        except ValueError as exc:
            storage["upload"] = None
            storage["upload_error"] = str(exc)
        refresh()

    def on_example(attr, old, new):
        storage["example"] = new
        storage["upload"] = None
        storage["upload_error"] = None
        refresh()

    def on_missing(attr, old, new):
        storage["missing_strategy"] = new
        refresh()

    upload.on_change("value", on_upload)
    example.on_change("value", on_example)
    missing.on_change("value", on_missing)

    storage.setdefault("example", DEFAULT_EXAMPLE)
    storage.setdefault("missing_strategy", "drop")
    # Fill the check table and the rows-affected bar as soon as the app opens.
    refresh()
    layout = row(
        column(upload, example, missing, msg, width=320),
        column(check_table, bar, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    return layout, {"load": refresh, "refresh": refresh}
