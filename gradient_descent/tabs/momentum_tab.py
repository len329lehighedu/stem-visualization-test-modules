"""Momentum tab: heavy-ball trail on the valley, compared with zero momentum."""
import numpy as np
from bokeh.io import curdoc
from bokeh.models import ColumnDataSource, Select, Slider, Button, Div
from bokeh.plotting import figure

from module_theme import control_panel, tab_layout, draw_points, draw_model, status_div, ok, error
from engine.landscapes import landscape_value_and_grad, X_DOMAIN, Y_DOMAIN
from engine.prediction import loss_verdict, reveal_text
from engine.checks import validate_settings

TAB = {"id": "momentum", "title": "Momentum", "order": 3}


def momentum_tab_layout(engine, storage):
    landscape = Select(title="Landscape", value="valley", options=[("valley", "Narrow valley (2D)")])
    lr = Slider(title="Learning rate", start=0.001, end=0.12, value=0.07, step=0.001)
    beta = Slider(title="Momentum", start=0.0, end=0.99, value=0.9, step=0.01)
    start_x = Slider(title="Start x (or click the valley)", start=X_DOMAIN[0], end=X_DOMAIN[1], value=4.0, step=0.1)
    start_y = Slider(title="Start y", start=Y_DOMAIN[0], end=Y_DOMAIN[1], value=2.0, step=0.1)
    predict = Select(title="My guess: converges, crawls, stalls or diverges", value="converges",
                     options=["converges", "crawls", "stalls", "diverges"])
    run_btn = Button(label="Run and reveal", button_type="primary")
    step = Slider(title="Step (time cursor)", start=0, end=200, value=0, step=1)
    play_btn = Button(label="Play", button_type="default")
    note = Div(text="<p>Heavy-ball momentum can make the loss non-monotone even when stable; "
                    "that is expected, not a bug.</p>")
    reveal = status_div()

    xs = np.linspace(X_DOMAIN[0], X_DOMAIN[1], 81)
    ys = np.linspace(Y_DOMAIN[0], Y_DOMAIN[1], 61)
    xx, yy = np.meshgrid(xs, ys)
    zz, _ = landscape_value_and_grad("valley", xx, yy)
    contour_src = ColumnDataSource(dict(x=xx.ravel(), y=yy.ravel(), z=zz.ravel()))
    trail_src = ColumnDataSource(dict(x=[], y=[]))
    pos_src = ColumnDataSource(dict(x=[], y=[]))
    loss_src = ColumnDataSource(dict(step=[], loss=[]))
    zero_src = ColumnDataSource(dict(step=[], loss=[]))
    marker_src = ColumnDataSource(dict(x=[], y=[]))
    last = {"traj": None, "zero": None}

    p = figure(title="Heavy-ball trail on the valley", x_axis_label="x", y_axis_label="y",
               height=380, sizing_mode="stretch_width", tools="tap,pan,wheel_zoom,reset")
    p.scatter("x", "y", source=contour_src, color="#aaaaaa", size=2, legend_label="valley contours")
    p.line("x", "y", source=trail_src, color="#1f77b4", line_width=2, legend_label="heavy-ball trail")
    draw_points(p, pos_src, "x", "y", "positions")
    p.scatter("x", "y", source=marker_src, color="#d62728", size=12, legend_label="time cursor")

    pl = figure(title="Loss versus step", x_axis_label="step", y_axis_label="loss",
                height=260, sizing_mode="stretch_width")
    draw_model(pl, loss_src, "step", "loss", "ball A, momentum")
    pl.line("step", "loss", source=zero_src, line_dash="dashed", color="#2ca02c",
            legend_label="ball A, zero momentum")

    def run():
        settings, messages = validate_settings(lr.value, beta.value, (start_x.value, start_y.value), "valley")
        if settings["start"] is None:
            reveal.text = error(messages[-1])
            return
        traj, flags = engine.run_descent("valley", settings["start"], settings["lr"], settings["beta"])
        zero, _ = engine.run_descent("valley", settings["start"], settings["lr"], 0.0)
        last["traj"], last["zero"] = traj, zero
        trail_src.data = dict(x=traj["x"], y=traj["y"])
        pos_src.data = dict(x=traj["x"], y=traj["y"])
        loss_src.data = dict(step=traj["step"], loss=traj["loss"])
        zero_src.data = dict(step=zero["step"], loss=zero["loss"])
        step.end = max(int(traj["step"][-1]), 1)
        step.value = 0
        outcome = loss_verdict(traj, flags)
        text = reveal_text(predict.value, outcome)
        reveal.text = error(flags["message"]) if flags["diverged"] else (
            ok(text) if outcome == "converges" else error(text))
        if messages:
            reveal.text = error(" ".join(messages))
        move_cursor()

    def move_cursor():
        t = last["traj"]
        if t is None:
            marker_src.data = dict(x=[], y=[])
            return
        i = min(int(step.value), len(t["x"]) - 1)
        marker_src.data = dict(x=[t["x"][i]], y=[t["y"][i]])

    def on_tap(event):
        settings, messages = validate_settings(lr.value, beta.value, (event.x, event.y), "valley")
        if settings["start"] is None:
            reveal.text = error(messages[-1])
            return
        start_x.value, start_y.value = settings["start"]
        reveal.text = ok("Start set. Press Run.")

    state = {"playing": None}

    def play_step():
        step.value = (int(step.value) + 1) % (int(step.end) + 1)

    def toggle_play():
        cb = state["playing"]
        if cb is None:
            state["playing"] = curdoc().add_periodic_callback(play_step, 100)
            play_btn.label = "Stop"
        else:
            curdoc().remove_periodic_callback(cb)
            state["playing"] = None
            play_btn.label = "Play"

    p.on_event("tap", on_tap)
    run_btn.on_click(run)
    play_btn.on_click(toggle_play)
    step.on_change("value", lambda attr, old, new: move_cursor())

    def refresh():
        pass

    panel = control_panel(
        ("Landscape", [landscape]),
        ("Ball A", [lr, beta]),
        ("Start", [start_x, start_y]),
        ("Predict", [predict]),
        ("Run", [run_btn, reveal]),
        ("Play", [step, play_btn]),
    )
    layout = tab_layout(panel, [note, p, pl],
                        intro="Add momentum and watch the trail; compare with zero momentum from the same start.")
    return layout, {"run": run, "refresh": refresh, "play": toggle_play}
