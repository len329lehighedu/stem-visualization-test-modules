"""Overfit exercise: predict first, then run the fixed overfit scenario."""
from bokeh.models import Button, ColumnDataSource, Select
from bokeh.plotting import figure

from module_theme import control_panel, draw_points, draw_model, facts_table, status_div, ok, tab_layout
from engine.train import best_epoch

TAB = {"title": "Overfit exercise", "order": 4}

PREDICTIONS = [("rise", "rise after training loss flattens"),
               ("fall", "keep falling with training loss")]


def overfit_tab_layout(engine, storage):
    """Draw the scenario's data on open; the button runs the fixed overfit scenario and reveals the result."""
    prediction = Select(title="My prediction: validation loss will rise or fall after training loss flattens",
                        value="rise", options=PREDICTIONS)
    run_btn = Button(label="Run the overfit scenario", button_type="primary")
    status = status_div()
    verdict = facts_table({"prediction": "not made", "validation loss minimum at epoch": "not run"})

    tr_src = ColumnDataSource(dict(x=[], y=[], label=[]))
    va_src = ColumnDataSource(dict(x=[], y=[], label=[]))
    bd_src = ColumnDataSource(dict(x=[], y=[]))
    loss_tr = ColumnDataSource(dict(epoch=[], loss=[]))
    loss_va = ColumnDataSource(dict(epoch=[], loss=[]))
    best_src = ColumnDataSource(dict(epoch=[], loss=[]))

    bfig = figure(title="Overfit boundary", x_axis_label="x1 (standardized)",
                  y_axis_label="x2 (standardized)", sizing_mode="stretch_width", height=460)
    # Same marker distinction as the Train tab: filled circles for training, open triangles for validation.
    draw_points(bfig, tr_src, "x", "y", "train")
    draw_points(bfig, va_src, "x", "y", "validation", marker="triangle", fill_alpha=0.0, line_width=2)
    # The boundary is drawn from a finer, smoothed contour (see engine.grid_maps), so it reads as one curve.
    draw_model(bfig, bd_src, "x", "y", "Decision boundary p=0.5")

    lfig = figure(title="Overfit loss per epoch", x_axis_label="epoch",
                  y_axis_label="binary cross-entropy loss", y_axis_type="log",
                  sizing_mode="stretch_width", height=300)
    lfig.y_range.start, lfig.y_range.end = 0.01, 0.8
    lfig.yaxis.ticker = [0.02, 0.05, 0.1, 0.2, 0.4, 0.8]
    lfig.line("epoch", "loss", source=loss_tr, line_width=3, legend_label="training loss")
    lfig.line("epoch", "loss", source=loss_va, line_width=2, line_dash="dashed", legend_label="validation loss")
    lfig.scatter("epoch", "loss", source=best_src, size=12, marker="diamond", color="firebrick",
                 legend_label="best epoch")
    lfig.legend.location = "top_right"

    def _show(run):
        d = run.dataset
        grid = engine.grid_maps(run.params)
        tr_src.data = dict(x=d["x_train"][:, 0], y=d["x_train"][:, 1], label=[str(v) for v in d["y_train"]])
        va_src.data = dict(x=d["x_val"][:, 0], y=d["x_val"][:, 1], label=[str(v) for v in d["y_val"]])
        bd_src.data = dict(x=grid["contour"]["x"], y=grid["contour"]["y"])
        h = run.history
        loss_tr.data = dict(epoch=h["epoch"], loss=h["train_loss"])
        loss_va.data = dict(epoch=h["epoch"], loss=h["val_loss"])
        b = best_epoch(run)
        best_src.data = dict(epoch=[b], loss=[h["val_loss"][b]])
        return b

    def refresh():
        # Draw the scenario's data and default state on open; the result waits for the button.
        try:
            run = engine.overfit_scenario(seed=42)
        except ValueError as err:
            status.text = f"<span style='color:#b00020'>{err}</span>"
            return
        _show(run)
        status.text = ok("Predict first, then press the button to run the scenario.")

    def run_scenario():
        pred = prediction.value
        run = engine.overfit_scenario(seed=42)
        b = _show(run)
        h = run.history
        rose = h["val_loss"][-1] > h["val_loss"][b]
        result = "rise" if rose else "fall"
        verdict.source.data = dict(name=["prediction", "validation loss minimum at epoch", "result"],
                                   value=[pred, str(b), result])
        match = "Your prediction was right." if pred == result else "Your prediction was wrong."
        status.text = ok(f"Validation loss ended {'above' if rose else 'at or below'} its minimum. {match}")

    def run():
        try:
            run_scenario()
        except ValueError as err:
            status.text = f"<span style='color:#b00020'>{err}</span>"

    run_btn.on_click(run)
    refresh()
    panel = control_panel(("Exercise", [prediction, run_btn, status]))
    layout = tab_layout(panel, [bfig, lfig], verdict,
                        intro="Predict first, then run the fixed overfit scenario: moons, noise 0.4, 60 points, "
                              "25 neurons, training share 0.5. Filled dots are training points, open triangles validation "
                              "points. It has its own run and does not change the run in the Train tab.")
    return layout, {"run": run_scenario, "refresh": refresh}
