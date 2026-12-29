"""Bowl tab: roll a ball down a simple bowl and watch the loss."""
import numpy as np
from bokeh.io import curdoc
from bokeh.models import ColumnDataSource, Select, Slider, Button, Div
from bokeh.plotting import figure

from module_theme import control_panel, tab_layout, draw_points, draw_model, status_div, ok, error
from engine.landscapes import landscape_value_and_grad, X_DOMAIN
from engine.prediction import compare_outcome, reveal_text, OUTCOMES
from engine.descent import stability_limit
from engine.checks import validate_settings

TAB = {"id": "bowl", "title": "Bowl", "order": 1}

BOWL_OPTIONS = ["converges", "crawls", "stalls", "diverges"]


def bowl_tab_layout(engine, storage):
    landscape = Select(title="Landscape", value="bowl", options=[("bowl", "Bowl")])
    lr_a = Slider(title="Learning rate", start=0.001, end=1.5, value=0.1, step=0.001)
    start = Slider(title="Start x (or click the curve)", start=X_DOMAIN[0], end=X_DOMAIN[1], value=3.0, step=0.1)
    predict = Select(title="My guess: converges, crawls, stalls or diverges", value="converges",
                     options=list(BOWL_OPTIONS))
    run_btn = Button(label="Run and reveal", button_type="primary")
    step = Slider(title="Step (time cursor)", start=0, end=200, value=0, step=1)
    play_btn = Button(label="Play", button_type="default")
    formula = Div(text="")
    reveal = status_div()

    grid = np.linspace(X_DOMAIN[0], X_DOMAIN[1], 401)
    f_grid, _ = landscape_value_and_grad("bowl", grid)
    land_src = ColumnDataSource(dict(x=grid, y=f_grid))
    pos_src = ColumnDataSource(dict(x=[], y=[], step=[]))
    loss_src = ColumnDataSource(dict(step=[], loss=[]))
    marker_src = ColumnDataSource(dict(x=[], y=[]))
    last = {"traj": None, "flags": None}

    p = figure(title="Ball on the bowl", x_axis_label="x (position)",
               y_axis_label="f(x) (loss)", height=360, sizing_mode="stretch_width",
               tools="tap,pan,wheel_zoom,reset")
    p.line("x", "y", source=land_src, color="#444444", line_width=2, legend_label="landscape")
    draw_points(p, pos_src, "x", "y", "ball positions")
    p.scatter("x", "y", source=marker_src, color="#d62728", size=12, legend_label="time cursor")

    pl = figure(title="Loss versus step", x_axis_label="step", y_axis_label="loss",
                height=260, sizing_mode="stretch_width")
    draw_model(pl, loss_src, "step", "loss", "ball A loss")

    def stability_text():
        """Show the slider rate against the real limit 2(1+beta)/h (h=2, beta=0)."""
        lim = stability_limit("bowl", 0.0)
        rate = float(lr_a.value)
        if rate < lim:
            verdict = f"the rate {rate:.3f} is below the limit: the loss should fall."
        else:
            verdict = f"the rate {rate:.3f} is at or above the limit: the loss may grow."
        formula.text = (f"<p>Stability: \\( \\eta < 2(1+\\beta)/h \\), here \\( \\eta < {lim:.1f} \\) "
                        f"(h = 2, \\( \\beta = 0 \\)). Current setting: {verdict}</p>")
    stability_text()

    def run():
        settings, messages = validate_settings(lr_a.value, 0.0, start.value, "bowl")
        if settings["start"] is None:
            reveal.text = error(messages[-1])
            return
        traj, flags = engine.run_descent("bowl", settings["start"], settings["lr"], 0.0)
        last["traj"], last["flags"] = traj, flags
        pos_src.data = dict(x=traj["x"], y=traj["loss"], step=traj["step"])
        loss_src.data = dict(step=traj["step"], loss=traj["loss"])
        step.end = max(int(traj["step"][-1]), 1)
        step.value = 0
        outcome = compare_outcome(traj, flags)
        status_msg = ok(reveal_text(predict.value, outcome))
        if flags["diverged"]:
            status_msg = error(flags["message"])
        if messages:
            status_msg = error(" ".join(messages))
        reveal.text = status_msg
        move_cursor()

    def move_cursor():
        t = last["traj"]
        if t is None:
            marker_src.data = dict(x=[], y=[])
            return
        i = min(int(step.value), len(t["x"]) - 1)
        marker_src.data = dict(x=[t["x"][i]], y=[t["loss"][i]])

    def on_tap(event):
        settings, messages = validate_settings(lr_a.value, 0.0, event.x, "bowl")
        if settings["start"] is None:
            reveal.text = error(messages[-1])
            return
        start.value = settings["start"]
        reveal.text = ok(f"Start set to x = {settings['start']:.2f}. Press Run.")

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
    lr_a.on_change("value", lambda attr, old, new: stability_text())

    def refresh():
        run()

    panel = control_panel(
        ("Landscape", [landscape]),
        ("Ball A", [lr_a]),
        ("Start", [start]),
        ("Predict", [predict]),
        ("Run", [run_btn, reveal]),
        ("Play", [step, play_btn]),
    )
    layout = tab_layout(panel, [formula, p, pl],
                        intro="Roll the ball down a simple bowl. Rates above 1.0 make the loss grow.")
    return layout, {"run": run, "refresh": refresh, "play": toggle_play}
