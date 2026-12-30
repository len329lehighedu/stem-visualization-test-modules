"""Test accuracy tab: C or gamma sweep showing train and test accuracy per setting."""
from bokeh.models import ColumnDataSource, Button, Select, Slider, DataTable, TableColumn, NumberFormatter
from bokeh.plotting import figure

from module_theme import (COLORS, control_panel, facts_table, error, ok,
                          status_div, tab_layout)
from engine import sweep
from engine.data import generate
from engine.model import Engine

TAB = {"id": "test_sweep", "title": "Test accuracy", "order": 4}
GRID = sweep.GRID


def test_sweep_tab_layout(engine, storage):
    """Build the Test accuracy tab; return (layout, actions)."""
    dataset = Select(title="Dataset", value="overlap", options=["easy", "overlap", "ring"])
    kernel = Select(title="Kernel", value="rbf", options=["linear", "rbf"])
    param = Select(title="Sweep C or gamma", value="C", options=["C", "gamma"])
    fixed_c = Slider(title="Fixed C = 1.00 (used when sweeping gamma)", start=-2, end=2, value=0, step=1)
    fixed_gamma = Slider(title="Fixed gamma = 1.00 (RBF only; used when sweeping C)", start=-2, end=2,
                         value=0, step=1)
    test_frac = Slider(title="Test fraction", start=0.2, end=0.5, value=0.3, step=0.05)
    noise = Slider(title="Noise multiplier", start=0.5, end=2, value=1, step=0.05)
    run_btn = Button(label="Run sweep", button_type="primary")
    status = status_div()
    facts = facts_table({"best train setting": "not run", "best test setting": "not run"})

    src_sweep = ColumnDataSource(dict(value=[], train=[], test=[]))
    src_table = ColumnDataSource(dict(value=[], train=[], test=[]))

    p = figure(title="Train and test accuracy over the sweep", sizing_mode="stretch_width", height=420,
               x_axis_type="log", y_range=(0.7, 1.0),
               x_axis_label="C or gamma (log scale)", y_axis_label="accuracy (axis from 0.7 to 1.0)")
    p.line("value", "train", source=src_sweep, line_color=COLORS["truth"],
           legend_label="train accuracy")
    p.scatter("value", "train", source=src_sweep, color=COLORS["truth"], size=8)
    p.line("value", "test", source=src_sweep, line_color=COLORS["data"],
           legend_label="test accuracy")
    p.scatter("value", "test", source=src_sweep, color=COLORS["data"], size=8)
    p.legend.location = "top_left"

    table = DataTable(source=src_table, width=560, height=260, columns=[
        TableColumn(field="value", title="sweep value", formatter=NumberFormatter(format="0.00")),
        TableColumn(field="train", title="train accuracy",
                    formatter=NumberFormatter(format="0.000")),
        TableColumn(field="test", title="test accuracy",
                    formatter=NumberFormatter(format="0.000")),
    ])

    def update_labels():
        fixed_c.title = f"Fixed C = {10.0 ** fixed_c.value:.2f} (used when sweeping gamma)"
        fixed_gamma.title = (f"Fixed gamma = {10.0 ** fixed_gamma.value:.2f} "
                             f"(RBF only; used when sweeping C)")

    def run_sweep():
        update_labels()
        try:
            split = Engine().make_split(generate(dataset.value, noise.value, seed=0),
                                        test_frac.value, seed=0)
            rows = sweep.run(split, kernel.value, param.value, GRID,
                             fixed_c=10.0 ** fixed_c.value,
                             fixed_gamma=10.0 ** fixed_gamma.value)
        except ValueError as exc:
            status.text = error(str(exc))
            return
        values = [r[0] for r in rows]
        train = [r[1] for r in rows]
        test = [r[2] for r in rows]
        src_sweep.data = dict(value=values, train=train, test=test)
        src_table.data = dict(value=values, train=train, test=test)
        best_tr = values[train.index(max(train))]
        best_te = values[test.index(max(test))]
        fixed = (f"fixed gamma {10.0 ** fixed_gamma.value:g}" if param.value == "C"
                 else f"fixed C {10.0 ** fixed_c.value:g}")
        facts.source.data = {"item": ["best train setting", "best test setting"],
                             "value": [best_tr, best_te]}
        status.text = ok(f"best training {param.value} {best_tr:g}; best test {param.value} "
                         f"{best_te:g}; {fixed} in use")

    def refresh():
        run_sweep()

    def on_fixed_change(attr, old, new):
        run_sweep()

    run_btn.on_click(run_sweep)
    fixed_c.on_change("value", on_fixed_change)
    fixed_gamma.on_change("value", on_fixed_change)
    run_sweep()
    panel = control_panel(("Data", [dataset, noise, test_frac]),
                          ("Model", [kernel]),
                          ("Sweep", [param, fixed_c, fixed_gamma]),
                          ("Run", [run_btn, status]))
    layout = tab_layout(panel, [p, table], facts,
                        intro="The best training score is not always the best model. Sweep C or gamma "
                              "and compare training and test accuracy on the same split; the other "
                              "parameter stays at its fixed value.")
    return layout, {"run_sweep": run_sweep, "refresh": refresh}
