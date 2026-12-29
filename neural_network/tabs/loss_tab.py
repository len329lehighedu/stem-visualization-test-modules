"""Loss tab: loss and accuracy curves of the shared run with the best-epoch marker."""
from bokeh.models import ColumnDataSource
from bokeh.plotting import figure

from module_theme import control_panel, tab_layout, facts_table, status_div, ok
from engine.train import best_epoch

TAB = {"title": "Loss", "order": 3}


def loss_tab_layout(engine, storage):
    """Plot training and validation loss and accuracy for the shared run."""
    status = status_div()
    tr = ColumnDataSource(dict(epoch=[], loss=[]))
    va = ColumnDataSource(dict(epoch=[], loss=[]))
    best = ColumnDataSource(dict(epoch=[], loss=[]))
    tr_acc = ColumnDataSource(dict(epoch=[], acc=[]))
    va_acc = ColumnDataSource(dict(epoch=[], acc=[]))

    lp = figure(title="Loss per epoch", x_axis_label="epoch", y_axis_label="binary cross-entropy loss",
                y_axis_type="log", sizing_mode="stretch_width", height=380)
    lp.line("epoch", "loss", source=tr, line_width=3, legend_label="training loss")
    lp.line("epoch", "loss", source=va, line_width=2, line_dash="dashed", legend_label="validation loss")
    lp.scatter("epoch", "loss", source=best, size=12, marker="diamond", color="firebrick",
               legend_label="best epoch")
    lp.legend.location = "top_right"

    ap = figure(title="Accuracy per epoch", x_axis_label="epoch", y_axis_label="accuracy",
                sizing_mode="stretch_width", height=300, y_range=(0.0, 1.0))
    ap.line("epoch", "acc", source=tr_acc, line_width=3, legend_label="training accuracy")
    ap.line("epoch", "acc", source=va_acc, line_width=2, line_dash="dashed", legend_label="validation accuracy")
    ap.legend.location = "bottom_right"

    facts = facts_table({"epoch": 0, "best epoch": "none yet"})

    def refresh():
        run = storage.get("run")
        if run is None:
            status.text = ok("No run yet. Press Train on the Train tab.")
            return
        h = run.history
        ep = h["epoch"]
        tr.data = dict(epoch=ep, loss=h["train_loss"])
        va.data = dict(epoch=ep, loss=h["val_loss"])
        b = best_epoch(run)
        best.data = dict(epoch=[ep[b]], loss=[h["val_loss"][b]])
        tr_acc.data = dict(epoch=ep, acc=h["train_acc"])
        va_acc.data = dict(epoch=ep, acc=h["val_acc"])
        facts.source.data = dict(name=["epoch", "best epoch"], value=[str(run.epoch), str(b)])
        status.text = ok(f"Showing epoch {run.epoch}.")

    refresh()
    # Plots over time take the whole page width: the root Tabs and this row stretch with the window,
    # and the control panel keeps its fixed width beside the plots.
    layout = tab_layout(control_panel(("Shared run", [status])), [lp, ap], facts,
                        intro="Training and validation loss over epochs for the run in the Train tab. "
                              "Where the curves separate, the model is overfitting. This tab has no controls.")
    layout.sizing_mode = "stretch_width"
    return layout, {"refresh": refresh}
