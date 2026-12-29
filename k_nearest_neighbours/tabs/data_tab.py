"""Data tab: layout, label noise, training size, resample and best-k readout."""
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, Button, DataTable, Div, NumberFormatter, Select, Slider, TableColumn
from bokeh.plotting import figure

from engine.datasets import LAYOUTS, make_layout

TAB = {"id": "data", "title": "Data and resample", "order": 3}

COUNT_MEASURES = ("training points", "best k (smallest on ties)")


def data_tab_layout(engine, storage):
    """Build the Data tab; returns (layout, actions)."""
    s = storage.setdefault("settings", {"layout": "moons", "label_noise": 0.1, "n_train": 100, "resample_counter": 0})
    layout_sel = Select(title="Layout", value=s["layout"], options=list(LAYOUTS))
    noise = Slider(start=0.0, end=0.4, value=s["label_noise"], step=0.01, title="Label noise (fraction of training labels flipped)")
    n_train = Slider(start=10, end=300, value=s["n_train"], step=1, title="Training points")
    resample_btn = Button(label="Resample training set", button_type="primary")
    status = Div(text="")
    # Two kinds of training point so flipped labels get their own visible marker.
    train_src = ColumnDataSource(data=dict(x1=[], x2=[]))
    flip_src = ColumnDataSource(data=dict(x1=[], x2=[]))
    test_src = ColumnDataSource(data=dict(x1=[], x2=[]))
    best_src = ColumnDataSource(data=dict(measure=[], value=[]))

    plot = figure(title="Training and test points", x_axis_label="x1", y_axis_label="x2",
                  sizing_mode="stretch_width", height=440, tools="pan,wheel_zoom,reset")
    plot.circle("x1", "x2", source=train_src, size=9, color="#1f77b4", legend_label="training (circles)")
    plot.x("x1", "x2", source=flip_src, size=12, line_width=2.5, color="#d62728", legend_label="training, flipped label (x)")
    plot.triangle("x1", "x2", source=test_src, size=10, color="#2ca02c", legend_label="test (triangles)")
    table = DataTable(
        source=best_src,
        columns=[TableColumn(field="measure", title="measure"),
                 TableColumn(field="value", title="value", formatter=NumberFormatter(format="0.000"))],
        width=420, height=120,
    )

    def _sync():
        s["layout"] = layout_sel.value
        s["label_noise"] = float(noise.value)
        s["n_train"] = int(n_train.value)

    def _readout_values(best_k, test_error, n_points):
        """Counts and k as integers; the test error keeps three decimals."""
        return [int(best_k), float(test_error), int(n_points)]

    def refresh():
        """Draw the default preview and the best-k readout for the current settings."""
        _sync()
        try:
            run = engine.build_run(s["layout"], s["n_train"], s["label_noise"], s["resample_counter"])
            x = run["train_x"]
            y = run["train_y"]
            clean_y = make_layout(s["layout"], s["n_train"], run["train_seed"], 0.0)[1]
            flipped = clean_y != y
            train_src.data = dict(x1=x[~flipped, 0], x2=x[~flipped, 1])
            flip_src.data = dict(x1=x[flipped, 0], x2=x[flipped, 1])
            test_src.data = dict(x1=run["test_x"][:, 0], x2=run["test_x"][:, 1])
            best = engine.best_k(run)
            best_src.data = dict(
                measure=["best k (smallest on ties)", "test error at best k", "training points"],
                value=_readout_values(best, run["test_error"][best - 1], s["n_train"]),
            )
            status.text = (f"<p>Training seed {run['train_seed']}; test set is fixed (seed {run['test_seed']}); "
                           f"{int(flipped.sum())} training labels flipped.</p>")
        except ValueError as exc:
            status.text = f"<p style='color:#b00020'><b>Error:</b> {exc}</p>"

    def resample():
        """Advance the resample counter and redraw with a new training sample."""
        s["resample_counter"] = int(s["resample_counter"]) + 1
        refresh()

    layout_sel.on_change("value", lambda attr, old, new: refresh())
    noise.on_change("value", lambda attr, old, new: refresh())
    n_train.on_change("value", lambda attr, old, new: refresh())
    resample_btn.on_click(lambda: resample())

    layout = column(Div(text="<h3>Data and resample</h3><p>Change the data to see how label noise and training size move the best k.</p>"),
                    layout_sel, noise, n_train, resample_btn, status, plot, table, sizing_mode="stretch_width")
    return layout, {"refresh": refresh, "resample": resample}


TAB = TAB
