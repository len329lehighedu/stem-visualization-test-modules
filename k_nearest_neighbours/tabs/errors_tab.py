"""Errors tab: training and test error against k, plus exact counts."""
import numpy as np
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, DataTable, Div, NumberFormatter, Slider, TableColumn
from bokeh.plotting import figure

TAB = {"id": "errors", "title": "Errors", "order": 2}

COUNT_MEASURES = ("training errors (count)", "test errors (count)")


def errors_tab_layout(engine, storage):
    """Build the Errors tab; returns (layout, actions)."""
    storage.setdefault("settings", {"layout": "moons", "label_noise": 0.1, "n_train": 100, "resample_counter": 0})
    k_marker = Slider(start=1, end=99, value=5, step=1, title="current k (linked to Boundary)")
    status = Div(text="")
    curve_src = ColumnDataSource(data=dict(k=[], train=[], test=[]))
    marker_src = ColumnDataSource(data=dict(k=[], y=[]))
    table_src = ColumnDataSource(data=dict(measure=[], value=[]))

    plot = figure(title="Error against k", x_axis_label="k", y_axis_label="error rate",
                  sizing_mode="stretch_width", height=420, tools="pan,wheel_zoom,reset",
                  y_range=(0.0, 0.6))
    plot.line("k", "train", source=curve_src, line_width=2, color="#1f77b4", legend_label="training error")
    plot.line("k", "test", source=curve_src, line_width=2, color="#d62728", line_dash="dashed",
              legend_label="test error")
    plot.scatter("k", "y", source=marker_src, size=12, color="black", marker="diamond", legend_label="current k")
    plot.yaxis.ticker.desired_num_ticks = 6
    plot.xaxis.ticker.desired_num_ticks = 10
    # Legend outside the plot area, above it, so it never covers a curve.
    plot.legend.location = "top_left"
    plot.legend.orientation = "horizontal"
    plot.add_layout(plot.legend[0], "above")

    columns = [
        TableColumn(field="measure", title="measure"),
        TableColumn(field="value", title="value", formatter=NumberFormatter(format="0.000")),
    ]
    table = DataTable(source=table_src, columns=columns, width=420, height=200)

    def _table_values(rows):
        """Counts as integers, accuracies with three decimals."""
        values = []
        for measure, value in rows:
            values.append(int(value) if measure in COUNT_MEASURES else float(value))
        return values

    def refresh():
        """Redraw the curves, marker and table for the current settings and k."""
        s = storage["settings"]
        k = int(k_marker.value)
        try:
            run = engine.build_run(s["layout"], s["n_train"], s["label_noise"], s["resample_counter"])
            engine.validate_k(k, run["n_train"])
            ks = np.arange(1, run["k_max"] + 1)
            curve_src.data = dict(k=ks, train=run["train_error"], test=run["test_error"])
            marker_src.data = dict(k=[k], y=[float(run["test_error"][k - 1])])
            rows = engine.accuracy_table(run, k)
            table_src.data = dict(measure=[m for m, _ in rows], value=_table_values(rows))
            status.text = f"<p>Best k for this training set (smallest k on ties): {engine.best_k(run)}.</p>"
        except ValueError as exc:
            status.text = f"<p style='color:#b00020'><b>Error:</b> {exc}</p>"

    k_marker.on_change("value", lambda attr, old, new: refresh())

    layout = column(Div(text="<h3>Errors</h3><p>Compare training and test error for every k.</p>"),
                    k_marker, status, plot, table, sizing_mode="stretch_width")
    return layout, {"refresh": refresh}


TAB = TAB
