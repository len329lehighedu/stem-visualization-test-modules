"""Train tab: dataset controls, live boundary and loss curves for the shared run."""
from bokeh.models import Button, ColumnDataSource, Select, Slider
from bokeh.plotting import figure

from module_theme import control_panel, draw_points, draw_model, facts_table, ok, status_div, tab_layout
from engine import data as data_mod
from engine.train import train_chunk, best_epoch, TrainRun

TAB = {"title": "Train", "order": 1}
CHUNK = 10


def _empty():
    return dict(x=[], y=[], label=[])


def train_tab_layout(engine, storage):
    """Build the Train tab; storage["run"] holds the shared run, storage["settings"] the controls."""
    dataset = Select(title="Dataset", value="moons", options=list(data_mod.DATASETS))
    noise = Slider(title="Noise (sd, 0 to 0.6)", start=0.0, end=0.6, value=0.25, step=0.05)
    n_points = Slider(title="Number of points (40 to 400)", start=40, end=400, value=100, step=10)
    train_frac = Slider(title="Training share (0.3 to 0.8)", start=0.3, end=0.8, value=0.5, step=0.05)
    n_hidden = Slider(title="Hidden neurons (1 to 30)", start=1, end=30, value=4, step=1)
    lr = Slider(title="Learning rate (0.01 to 1.0)", start=0.01, end=1.0, value=0.3, step=0.01)
    max_epochs = Slider(title="Max epochs (100 to 3000)", start=100, end=3000, value=1500, step=100)
    train_btn = Button(label="Train", button_type="primary")
    pause_btn = Button(label="Pause")
    step_btn = Button(label="Step one epoch")
    reset_btn = Button(label="Reset")
    status = status_div()
    paused = {"flag": True}
    storage.setdefault("settings", {})

    tr_src = ColumnDataSource(_empty())
    va_src = ColumnDataSource(_empty())
    bd_src = ColumnDataSource(dict(x=[], y=[]))
    loss_tr = ColumnDataSource(dict(epoch=[], loss=[]))
    loss_va = ColumnDataSource(dict(epoch=[], loss=[]))
    best_src = ColumnDataSource(dict(epoch=[], loss=[]))

    boundary = figure(title="Decision boundary", x_axis_label="x1 (standardized)",
                      y_axis_label="x2 (standardized)", sizing_mode="stretch_width", height=460)
    # Training points: filled circles. Validation points: open triangles, so the learner can tell
    # which points the boundary bends around and which it misclassifies.
    draw_points(boundary, tr_src, "x", "y", "train")
    draw_points(boundary, va_src, "x", "y", "validation", marker="triangle", fill_alpha=0.0, line_width=2)
    draw_model(boundary, bd_src, "x", "y", "Decision boundary p=0.5")

    loss_plot = figure(title="Loss per epoch", x_axis_label="epoch",
                       y_axis_label="binary cross-entropy loss", y_axis_type="log",
                       sizing_mode="stretch_width", height=300)
    loss_plot.y_range.start, loss_plot.y_range.end = 0.01, 0.8
    loss_plot.yaxis.ticker = [0.02, 0.05, 0.1, 0.2, 0.4, 0.8]
    loss_plot.line("epoch", "loss", source=loss_tr, line_width=3, legend_label="training loss")
    loss_plot.line("epoch", "loss", source=loss_va, line_width=2, line_dash="dashed",
                   legend_label="validation loss")
    loss_plot.scatter("epoch", "loss", source=best_src, size=12, marker="diamond",
                      color="firebrick", legend_label="best epoch")
    loss_plot.legend.location = "top_right"
    facts = facts_table({"epoch": 0, "best epoch (lowest val loss)": "none yet"})

    def _settings():
        return {"name": dataset.value, "noise_sd": noise.value, "n_points": n_points.value,
                "train_fraction": train_frac.value, "n_hidden": n_hidden.value,
                "learning_rate": lr.value, "max_epochs": max_epochs.value}

    def _show_run(run, note):
        d = run.dataset
        grid = engine.grid_maps(run.params)
        tr_src.data = dict(x=d["x_train"][:, 0], y=d["x_train"][:, 1], label=[str(v) for v in d["y_train"]])
        va_src.data = dict(x=d["x_val"][:, 0], y=d["x_val"][:, 1], label=[str(v) for v in d["y_val"]])
        bd_src.data = dict(x=grid["contour"]["x"], y=grid["contour"]["y"])
        h = run.history
        ep = h["epoch"]
        loss_tr.data = dict(epoch=ep, loss=h["train_loss"])
        loss_va.data = dict(epoch=ep, loss=h["val_loss"])
        b = best_epoch(run)
        best_src.data = dict(epoch=[ep[b]], loss=[h["val_loss"][b]])
        facts.source.data = facts_table_data({"epoch": run.epoch, "best epoch (lowest val loss)": b})
        status.text = note

    def _rebuild():
        s = _settings()
        checked = engine.check_controls(n_hidden=s["n_hidden"], noise_sd=s["noise_sd"],
                                        n_points=s["n_points"], train_fraction=s["train_fraction"],
                                        learning_rate=s["learning_rate"], max_epochs=s["max_epochs"])
        ds = engine.make_dataset(s["name"], checked["noise_sd"], checked["n_points"],
                                 checked["train_fraction"], seed=42)
        return TrainRun(ds, checked["n_hidden"], checked["learning_rate"], checked["max_epochs"], seed=42)

    def train():
        try:
            run = storage.get("run")
            s = _settings()
            if run is None or run.done or _stale(run, s):
                run = _rebuild()
                storage["run"] = run
                storage["settings_used"] = s
            paused["flag"] = False
            todo = min(CHUNK, run.config["max_epochs"] - run.epoch)
            if todo > 0:
                train_chunk(run, todo)
            _show_run(run, ok(f"Training: epoch {run.epoch}."))
        except ValueError as err:
            status.text = f"<span style='color:#b00020'>{err}</span>"

    def pause():
        paused["flag"] = True
        status.text = ok("Paused. Step one epoch or press Train to resume.")

    def step():
        try:
            run = storage.get("run")
            if run is None:
                run = _rebuild()
                storage["run"] = run
                storage["settings_used"] = _settings()
            train_chunk(run, 1)
            _show_run(run, ok(f"Stepped to epoch {run.epoch}."))
        except ValueError as err:
            status.text = f"<span style='color:#b00020'>{err}</span>"

    def reset():
        storage.pop("run", None)
        storage.pop("settings_used", None)
        paused["flag"] = True
        try:
            run = _rebuild()
        except ValueError as err:
            status.text = f"<span style='color:#b00020'>{err}</span>"
            return
        storage["run"] = run
        storage["settings_used"] = _settings()
        _show_run(run, ok("Reset to epoch 0 with the same settings."))

    def refresh():
        run = storage.get("run")
        if run is None:
            s = _settings()
            try:
                run = _rebuild()
            except ValueError as err:
                status.text = f"<span style='color:#b00020'>{err}</span>"
                return
            storage["run"] = run
            storage["settings_used"] = s
            _show_run(run, ok("Press Train to start."))
            return
        note = ok(f"Epoch {run.epoch}.")
        if _stale(run, _settings()):
            note = ok(f"Epoch {run.epoch}. Settings changed: this result is from old settings. Press Train to rebuild.")
        _show_run(run, note)

    def _stale(run, s):
        return storage.get("settings_used") != s

    def _changed(attr, old, new):
        refresh()

    for w in (dataset, noise, n_points, train_frac, n_hidden, lr, max_epochs):
        w.on_change("value", _changed)
    train_btn.on_click(train)
    pause_btn.on_click(pause)
    step_btn.on_click(step)
    reset_btn.on_click(reset)
    refresh()

    panel = control_panel(
        ("Data", [dataset, noise, n_points, train_frac]),
        ("Model", [n_hidden, lr, max_epochs]),
        ("Run", [train_btn, pause_btn, step_btn, reset_btn, status]),
    )
    main = [boundary, loss_plot]
    layout = tab_layout(panel, main, facts,
                        intro="Watch the boundary form and the loss curves grow as the network trains. "
                              "Filled dots are training points, open triangles validation points. "
                              "Where the loss curves separate, the model is overfitting.")
    actions = {"train": train, "pause": pause, "step": step, "reset": reset, "refresh": refresh}
    return layout, actions


def facts_table_data(values):
    """Column data for a facts table built from a plain dict."""
    return dict(name=list(values.keys()), value=[str(v) for v in values.values()])
